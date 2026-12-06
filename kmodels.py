"""Keras helpers: configurable MLP + CNN, transfer learning, fixed-epoch training
(NO early stopping, NO restore_best_weights), label smoothing / focal loss, cosine LR.
"""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from common import CLASSES, SEED, blocks_to_numpy, class_weights, detect_device


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def sparse_categorical_focal_loss(gamma=2.0, n_classes=None):
    """Focal loss for sparse integer labels."""
    n_classes = n_classes or len(CLASSES)

    def loss(y_true, y_pred):
        y_true = keras.ops.cast(keras.ops.reshape(y_true, [-1]), "int32")
        y_pred = keras.ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
        # one-hot
        y_oh = keras.ops.one_hot(y_true, n_classes)
        pt = keras.ops.sum(y_oh * y_pred, axis=-1)
        return keras.ops.mean(-((1.0 - pt) ** gamma) * keras.ops.log(pt))

    return loss


def make_loss(name="cce", label_smoothing=0.1, n_classes=None):
    n_classes = n_classes or len(CLASSES)
    if name == "focal":
        return sparse_categorical_focal_loss(gamma=2.0, n_classes=n_classes)
    # Keras 3: label_smoothing works with sparse via conversion
    if label_smoothing and label_smoothing > 0:
        # use categorical with smoothing
        def loss(y_true, y_pred):
            y_true = keras.ops.cast(keras.ops.reshape(y_true, [-1]), "int32")
            y_oh = keras.ops.one_hot(y_true, n_classes)
            # smooth
            y_oh = y_oh * (1.0 - label_smoothing) + label_smoothing / n_classes
            y_pred = keras.ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
            return keras.ops.mean(-keras.ops.sum(y_oh * keras.ops.log(y_pred), axis=-1))
        return loss
    return "sparse_categorical_crossentropy"


# ---------------------------------------------------------------------------
# MLP (configurable depth / width)
# ---------------------------------------------------------------------------
def build_mlp(input_dim, widths=(512, 256, 128), dropout=0.3, noise=0.05,
              n_classes=None):
    n_classes = n_classes or len(CLASSES)
    inp = keras.Input(shape=(input_dim,), name="x")
    x = layers.GaussianNoise(noise, name="noise")(inp)
    for i, w in enumerate(widths):
        x = layers.Dense(w, name="dense_%d" % i)(x)
        x = layers.BatchNormalization(name="bn_%d" % i)(x)
        x = layers.Activation("relu", name="relu_%d" % i)(x)
        x = layers.Dropout(dropout, name="drop_%d" % i)(x)
    out = layers.Dense(n_classes, activation="softmax", name="out")(x)
    return keras.Model(inp, out, name="landmark_mlp")


def count_mlp_layers(model):
    """Return (n_dense_hidden, n_total_trainable_layers)."""
    dense = [l for l in model.layers if isinstance(l, layers.Dense) and l.name != "out"]
    return len(dense), len([l for l in model.layers if l.trainable and l.weights])


# ---------------------------------------------------------------------------
# CNN from scratch (configurable depth)
# ---------------------------------------------------------------------------
def build_cnn(n_classes=None, img_size=48, n_blocks=3, convs_per_block=2,
              base_filters=32, dropout=0.25, dense_units=128):
    """Small CNN on grayscale (H,W,1). n_blocks in {2,3,4,5}, filters double each block."""
    n_classes = n_classes or len(CLASSES)
    inp = keras.Input((img_size, img_size, 1))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.1)(x)
    f = base_filters
    for b in range(n_blocks):
        for _ in range(convs_per_block):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout)(x)
        f = min(f * 2, 256)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(min(0.5, dropout + 0.15))(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x), name="pixel_cnn")


def count_cnn_layers(model):
    n_conv = sum(1 for l in model.layers if isinstance(l, layers.Conv2D))
    n_dense = sum(1 for l in model.layers if isinstance(l, layers.Dense))
    return n_conv, n_dense, n_conv + n_dense


# ---------------------------------------------------------------------------
# Transfer learning (MobileNetV2 / EfficientNetB0) — CPU-friendly sizes
# ---------------------------------------------------------------------------
def build_transfer(backbone="mobilenetv2", img_size=96, n_classes=None,
                   freeze_backbone=True, unfreeze_last=0):
    """ImageNet backbone + small head. Input is RGB (H,W,3).
    unfreeze_last: number of top backbone layers to make trainable (0 = fully frozen).
    BatchNorm layers are kept frozen during fine-tuning for stability.
    """
    n_classes = n_classes or len(CLASSES)
    if backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(
            input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
        preprocess = keras.applications.mobilenet_v2.preprocess_input
    elif backbone == "efficientnetb0":
        base = keras.applications.EfficientNetB0(
            input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
        preprocess = keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError("backbone must be mobilenetv2 or efficientnetb0")

    base.trainable = False
    if unfreeze_last and unfreeze_last > 0:
        for layer in base.layers[-unfreeze_last:]:
            layer.trainable = True
        # freeze BN for stable fine-tuning
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    inp = keras.Input((img_size, img_size, 3))
    # augmentation à la volée (train only via Keras layers)
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.10)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.RandomContrast(0.10)(x)
    x = layers.Lambda(preprocess, name="preprocess")(x)
    # training=False keeps BN in inference mode (important for frozen/fine-tuned BN)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    model = keras.Model(inp, out, name="%s_transfer" % backbone)
    return model, base


# ---------------------------------------------------------------------------
# Training (FIXED epochs, optional cosine decay, ReduceLROnPlateau allowed)
# ---------------------------------------------------------------------------
class EpochMetrics(keras.callbacks.Callback):
    """After every epoch: macro precision / recall / F1 on the validation set."""

    def __init__(self, Xva, yva):
        super().__init__()
        self.X, self.y = Xva, yva
        self.rec = {"val_precision": [], "val_recall": [], "val_f1": []}

    def on_epoch_end(self, epoch, logs=None):
        from sklearn.metrics import precision_recall_fscore_support
        p = self.model.predict(self.X, batch_size=64, verbose=0).argmax(1)
        pr, rc, f1, _ = precision_recall_fscore_support(self.y, p, average="macro", zero_division=0)
        for k, v in zip(self.rec, (pr, rc, f1)):
            self.rec[k].append(float(v))


class LRTracker(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.lrs = []

    def on_epoch_end(self, epoch, logs=None):
        try:
            lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        except Exception:
            try:
                lr = float(self.model.optimizer.learning_rate.numpy())
            except Exception:
                lr = float(keras.backend.get_value(self.model.optimizer.learning_rate))
        self.lrs.append(lr)


def _cosine_schedule(epochs, lr0=1e-3, lr_min=1e-5):
    def fn(epoch, lr):
        # epoch is 0-based in LearningRateScheduler
        import math
        return lr_min + 0.5 * (lr0 - lr_min) * (1.0 + math.cos(math.pi * epoch / max(1, epochs - 1)))
    return fn


def freeze_batchnorm(model):
    """Freeze BatchNorm layers (useful when fine-tuning a pretrained backbone)."""
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def enable_mixed_precision(enabled=False):
    """Optional mixed precision for GPU. Safe to call even without GPU."""
    if not enabled:
        return
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
        print("mixed precision: float16")
    except Exception as e:
        print("mixed precision not enabled:", e)


def fit_keras(model, Xtr, ytr, Xva, yva, epochs=40, lr=1e-3, batch=None, cw_power=0.0,
              lr_schedule="plateau", loss="cce", label_smoothing=0.1, verbose=2,
              n_classes=None, early_stopping=False, patience=8, min_delta=1e-4):
    """Train a Keras model.
    - By default trains for fixed `epochs` (no early stopping) to keep curves comparable.
    - Set early_stopping=True to stop on val_loss (restore best weights) when needed.
    lr_schedule: 'plateau' | 'cosine' | None
    """
    keras.utils.set_random_seed(SEED)
    has_gpu, default_batch, _ = detect_device()
    batch = batch or default_batch
    n_classes = n_classes or int(max(ytr.max(), yva.max()) + 1)

    loss_fn = make_loss(loss, label_smoothing=label_smoothing, n_classes=n_classes)
    opt = keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])

    em = EpochMetrics(Xva, yva)
    lr_track = LRTracker()
    cbs = [em, lr_track]
    if lr_schedule == "plateau":
        cbs.append(keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=4, min_lr=1e-6))
    elif lr_schedule == "cosine":
        cbs.append(keras.callbacks.LearningRateScheduler(_cosine_schedule(epochs, lr)))
    if early_stopping:
        cbs.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                 min_delta=min_delta, restore_best_weights=True))

    cw = class_weights(ytr, cw_power) if cw_power and cw_power > 0 else None
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch,
                  class_weight=cw, callbacks=cbs, verbose=verbose)
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    hist.update(em.rec)
    hist["lr"] = lr_track.lrs
    return hist


fit_mlp = fit_keras  # backwards-compatible name


# ---------------------------------------------------------------------------
# Keras <-> numpy blocks (MLP only)
# ---------------------------------------------------------------------------
def keras_to_blocks(model):
    blocks, i = [], 0
    while True:
        try:
            d = model.get_layer("dense_%d" % i)
        except ValueError:
            break
        bn = model.get_layer("bn_%d" % i)
        W, b = d.get_weights()
        g, be, mu, var = bn.get_weights()
        blocks.append(dict(W=W, b=b, gamma=g, beta=be, mean=mu, var=var, eps=float(bn.epsilon)))
        i += 1
    out = tuple(model.get_layer("out").get_weights())
    return blocks, out


def blocks_to_keras(input_dim, blocks, out, dropout=0.3, noise=0.05):
    widths = [k["W"].shape[1] for k in blocks]
    model = build_mlp(input_dim, widths, dropout, noise)
    for i, k in enumerate(blocks):
        model.get_layer("dense_%d" % i).set_weights([k["W"], k["b"]])
        model.get_layer("bn_%d" % i).set_weights([k["gamma"], k["beta"], k["mean"], k["var"]])
    model.get_layer("out").set_weights(list(out))
    return model


def keras_to_numpy(model):
    blocks, out = keras_to_blocks(model)
    return blocks_to_numpy(blocks, out)
