"""Shared helpers. No TensorFlow / OpenCV import here, so it stays light and testable."""
import pickle
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SEED = 42

CLASSES = ["angry", "disgusted", "fear", "happy", "neutral", "sad", "surprised"]
_ALIASES = {"disgusted": ["disgust"], "surprised": ["surprise"]}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def ensure_dirs():
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def list_images(root):
    """Find images for the 7 classes. Understands both layouts:
       A) root/face_angry, root/face_happy, ...   (GitHub repo layout)
       B) root/train/angry, root/test/angry, ...  (Kaggle msambare/fer2013 layout)
    """
    root = Path(root)
    found = {}
    for idx, c in enumerate(CLASSES):
        names = [c] + _ALIASES.get(c, [])
        dirs = [root / ("face_" + n) for n in names]
        for split in ("train", "test", "val", "validation"):
            dirs += [root / split / n for n in names]
        dirs += [root / n for n in names]
        for d in dirs:
            if d.is_dir():
                for p in d.iterdir():
                    if p.suffix.lower() in IMG_EXT:
                        found[str(p.resolve())] = idx
    if not found:
        raise SystemExit("No images found under %s (expected face_* folders or train/test/<emotion>)." % root)
    paths = sorted(found)
    labels = np.array([found[p] for p in paths], dtype=np.int64)
    return paths, labels


class Preprocessor:
    """Per-block standardisation. Blocks are 'lm', 'bs', 'hog' ...
    equalize=True gives every block the same total weight (useful for SVM-RBF,
    otherwise the 900 HOG dims would drown the ~290 landmark dims)."""

    def __init__(self, blocks, equalize=False, feature_version="v1"):
        self.blocks = list(blocks)
        self.equalize = equalize
        self.feature_version = feature_version
        self.mean, self.std, self.weight = {}, {}, {}

    def fit(self, feats):
        for b in self.blocks:
            x = feats[b].astype(np.float64)
            std = x.std(0)
            floor = max(1e-6, 0.1 * float(np.median(std)))
            self.mean[b] = x.mean(0).astype(np.float32)
            self.std[b] = np.maximum(std, floor).astype(np.float32)
            self.weight[b] = float(1.0 / np.sqrt(x.shape[1])) if self.equalize else 1.0
        return self

    def transform(self, feats):
        parts = []
        for b in self.blocks:
            x = np.atleast_2d(np.asarray(feats[b], dtype=np.float32))
            parts.append((x - self.mean[b]) / self.std[b] * self.weight[b])
        return np.concatenate(parts, axis=1).astype(np.float32)

    @property
    def dim(self):
        return int(sum(len(self.mean[b]) for b in self.blocks))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------
# Pure-numpy MLP (BatchNorm folded into Dense) -> very fast, no TensorFlow needed
# ----------------------------------------------------------------------------
class NumpyMLP:
    def __init__(self, layers, out):
        self.layers = [(W.astype(np.float32), b.astype(np.float32)) for W, b in layers]
        self.out = (out[0].astype(np.float32), out[1].astype(np.float32))

    def logits(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        for W, b in self.layers:
            x = np.maximum(x @ W + b, 0.0)
        return x @ self.out[0] + self.out[1]

    def predict_proba(self, x):
        z = self.logits(x)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x):
        return self.logits(x).argmax(axis=1)

    @property
    def n_params(self):
        return int(sum(W.size + b.size for W, b in self.layers) + self.out[0].size + self.out[1].size)

    def save(self, path):
        d = {"n": np.array(len(self.layers)), "Wo": self.out[0], "bo": self.out[1]}
        for i, (W, b) in enumerate(self.layers):
            d["W%d" % i], d["b%d" % i] = W, b
        np.savez(path, **d)

    @staticmethod
    def load(path):
        d = np.load(path)
        n = int(d["n"])
        return NumpyMLP([(d["W%d" % i], d["b%d" % i]) for i in range(n)], (d["Wo"], d["bo"]))


def blocks_to_numpy(blocks, out):
    """blocks: list of dict(W,b,gamma,beta,mean,var,eps). Folds BatchNorm into Dense."""
    layers = []
    for k in blocks:
        s = k["gamma"] / np.sqrt(k["var"] + k["eps"])
        layers.append((k["W"] * s, (k["b"] - k["mean"]) * s + k["beta"]))
    return NumpyMLP(layers, out)


def prune_blocks(blocks, out, ratio, min_units=8):
    """Structured pruning: remove whole neurons (columns) with the lowest importance
    = ||W[:, j]||_2 * |gamma_j|, and the matching rows in the next layer.
    The result is a genuinely smaller dense network (faster, not just sparse)."""
    new, keep_prev = [], None
    for k in blocks:
        W = k["W"] if keep_prev is None else k["W"][keep_prev, :]
        score = np.linalg.norm(W, axis=0) * np.abs(k["gamma"])
        n = W.shape[1]
        n_keep = min(n, max(min_units, int(round(n * (1.0 - ratio)))))
        keep = np.sort(np.argsort(score)[-n_keep:])
        new.append(dict(W=W[:, keep], b=k["b"][keep], gamma=k["gamma"][keep], beta=k["beta"][keep],
                        mean=k["mean"][keep], var=k["var"][keep], eps=k["eps"]))
        keep_prev = keep
    Wo, bo = out
    return new, (Wo[keep_prev, :], bo)


# ----------------------------------------------------------------------------
# Metrics / reporting
# ----------------------------------------------------------------------------
def class_weights(y, power=0.5):
    """Class weights = (balanced weights)^power. 0 -> none, 0.5 -> softened (default), 1 -> fully balanced."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    w = (counts.sum() / (len(CLASSES) * np.maximum(counts, 1))) ** power
    return {i: float(w[i]) for i in range(len(CLASSES))}


def compute_metrics(y, p):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return dict(acc=float(accuracy_score(y, p)),
                precision=float(precision_score(y, p, average="macro", zero_division=0)),
                recall=float(recall_score(y, p, average="macro", zero_division=0)),
                macro_f1=float(f1_score(y, p, average="macro")))


def save_confusion(y, p, path, title="", class_names=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    names = class_names or CLASSES
    n = len(names)
    cm = confusion_matrix(y, p, labels=list(range(n)), normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, "%.2f" % cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def latency_ms(fn, sample, n=200, warmup=30, repeats=5):
    """Best-of-`repeats` mean latency in ms (sub-millisecond timings are noisy on a busy PC)."""
    for _ in range(warmup):
        fn(sample)
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(n):
            fn(sample)
        best = min(best, (time.perf_counter() - t) / n * 1000.0)
    return best


def file_mb(path):
    return Path(path).stat().st_size / 1e6


def append_results(rows):
    import pandas as pd
    ensure_dirs()
    path = RESULTS_DIR / "all_results.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df]).drop_duplicates("experiment", keep="last")
    df.to_csv(path, index=False)
    return df


def load_features(path=None, feature_version=None):
    path = path or (DATA_DIR / "features.npz")
    d = np.load(path, allow_pickle=False)
    if feature_version == "v2" and "feature_version" not in d.files:
        raise ValueError("v2 feature archive is missing feature_version metadata")
    if feature_version is not None and "feature_version" in d.files:
        stored_version = str(d["feature_version"].item())
        if stored_version != feature_version:
            raise ValueError("feature archive is %s, expected %s" % (stored_version, feature_version))
    feats = {k: d[k] for k in ("lm", "bs", "hog", "pix")}
    return feats, d["y"], d["split"]


# ----------------------------------------------------------------------------
# Run naming (supports the "_aug" suffix), model paths, smoothing, augmentation plan
# ----------------------------------------------------------------------------
def resolve_run(set_arg=None, suffix_arg=None):
    """-> (feature_set, safe_name). Reads models/best_mlp.json written by train.py when --set is omitted."""
    import json
    best = {}
    p = MODELS_DIR / "best_mlp.json"
    if p.exists():
        best = json.loads(p.read_text())
    fs = set_arg or best.get("set")
    if fs is None:
        raise SystemExit("No models/best_mlp.json: run train.py first or pass --set.")
    if suffix_arg is not None:
        suffix = suffix_arg
    else:
        suffix = best.get("suffix", "") if set_arg is None else ""
    return fs, fs.replace("+", "_") + suffix


def model_npz_path(safe, tag="mlp"):
    if tag == "mlp":
        cands = [MODELS_DIR / ("%s_mlp.npz" % safe)]
    else:  # prune.py writes <safe>_pruned50.npz ; accept the <safe>_mlp_pruned50.npz spelling too
        cands = [MODELS_DIR / ("%s_%s.npz" % (safe, tag)), MODELS_DIR / ("%s_mlp_%s.npz" % (safe, tag))]
    for c in cands:
        if c.exists():
            return c
    raise SystemExit("Model not found, tried: " + ", ".join(str(c) for c in cands))


class Smoother:
    """Temporal smoothing for the webcam: time-based EMA on probabilities (independent of FPS) +
    hysteresis (the displayed label only changes when the new class is clearly ahead)."""

    def __init__(self, tau=0.35, margin=0.08, reset=0.7):
        self.tau, self.margin, self.reset = tau, margin, reset
        self.prob = self.shown = self.last = None

    def update(self, p, now):
        if self.prob is None or (now - self.last) > self.reset:   # first frame, or face was lost
            self.prob, self.shown = np.array(p, dtype=np.float64), int(np.argmax(p))
        else:
            a = 1.0 if self.tau <= 0 else 1.0 - float(np.exp(-(now - self.last) / self.tau))
            self.prob = self.prob + a * (np.asarray(p) - self.prob)
            cand = int(self.prob.argmax())
            if cand != self.shown and self.prob[cand] > self.prob[self.shown] + self.margin:
                self.shown = cand
        self.last = now
        return self.shown, self.prob


def plan_augmentation(y, split, target_ratio=0.6, max_per_image=6, seed=SEED,
                       target_count=None, reference="auto"):
    """Which TRAIN images to augment (never val/test -> no leakage).
    Only classes below the target are topped up.
    reference: 'auto' (median when imbalanced), 'median', 'max'.
    """
    rng = np.random.RandomState(seed)
    tr = np.where(split == 0)[0]
    n_cls = int(y.max()) + 1
    counts = np.bincount(y[tr], minlength=n_cls)
    nonzero = counts[counts > 0]
    if target_count is not None:
        target = int(target_count)
    else:
        ref = reference
        if ref == "auto":
            ref = "median" if (nonzero.max() / max(1, nonzero.min()) > 3) else "max"
        base = float(np.median(nonzero)) if ref == "median" else float(nonzero.max())
        target = int(base * target_ratio)
    jobs = []
    for c in range(n_cls):
        idx = tr[y[tr] == c]
        need = target - len(idx)
        if need <= 0 or len(idx) == 0:
            continue
        n_each = min(max_per_image, int(np.ceil(need / len(idx))))
        for i in np.tile(idx, n_each)[:need]:
            jobs.append((int(i), int(rng.randint(0, 2 ** 31 - 1))))
    return jobs, counts, target


# ----------------------------------------------------------------------------
# Plots: convergence curves, per-class precision/recall/F1, model comparison
# ----------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_curves(hist, path, title=""):
    """Convergence curves of a Keras run: loss, accuracy (train vs validation) and validation macro
    precision / recall / F1 per epoch. No early stopping: every epoch is shown."""
    plt = _plt()
    ep = np.arange(1, len(hist["loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, hist["loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set_title("Loss (convergence)")
    ax[1].plot(ep, hist["accuracy"], label="train")
    ax[1].plot(ep, hist["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy")
    for k, lab in (("val_precision", "precision"), ("val_recall", "recall"), ("val_f1", "F1")):
        if k in hist:
            ax[2].plot(ep, hist[k], label=lab)
    ax[2].set_title("Validation precision / recall / F1 (macro)")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_rf_curve(curve, path, title=""):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(curve["trees"], curve["val_acc"], "o-", label="accuracy")
    ax.plot(curve["trees"], curve["val_precision"], "s-", label="precision (macro)")
    ax.plot(curve["trees"], curve["val_f1"], "^-", label="F1 (macro)")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("validation score")
    ax.set_title("Random Forest convergence " + title)
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_per_class_bars(y, p, path, title=""):
    from sklearn.metrics import precision_recall_fscore_support
    plt = _plt()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=list(range(len(CLASSES))), zero_division=0)
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (v, lab) in enumerate(((pr, "precision"), (rc, "recall"), (f1, "F1"))):
        ax.bar(x + (i - 1) * 0.27, v, 0.27, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_comparison(rows, path):
    plt = _plt()
    names = [r["experiment"] for r in rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 2))
    for i, (k, lab) in enumerate((("test_acc", "accuracy"), ("precision", "precision"),
                                  ("recall", "recall"), ("macro_f1", "F1"))):
        ax.barh(y + (i - 1.5) * 0.2, [r[k] for r in rows], 0.2, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("Model comparison on the test set (macro precision / recall / F1)")
    ax.grid(axis="x", alpha=.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Hardware detection, hashing, balanced splits, enhanced metrics / diagnostics
# ----------------------------------------------------------------------------
def detect_device():
    """Return (has_gpu: bool, batch_size: int, img_size: int) adapted to hardware.
    CPU-only environments get smaller batch and 96px by default."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        has_gpu = len(gpus) > 0
    except Exception:
        has_gpu = False
    if has_gpu:
        return True, 64, 112
    return False, 32, 96


def image_hash(path_or_bytes, size=8):
    """Perceptual-ish hash (average hash) for near-duplicate removal. Works on path or uint8 array."""
    import cv2
    if isinstance(path_or_bytes, (str, Path)):
        img = cv2.imdecode(np.fromfile(str(path_or_bytes), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        img = path_or_bytes
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.shape[2] == 3 else img[..., 0]
    if img is None or img.size == 0:
        return None
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    avg = small.mean()
    bits = (small >= avg).flatten()
    # pack into a hex string
    n = 0
    for b in bits:
        n = (n << 1) | int(b)
    return format(n, "0%dx" % ((size * size + 3) // 4))


def deduplicate_paths(paths, labels, seed=SEED):
    """Remove exact / near-duplicates by average-hash. Keep first occurrence per hash.
    Returns filtered paths, labels, and number removed."""
    seen, keep_p, keep_y = set(), [], []
    for p, y in zip(paths, labels):
        h = image_hash(p)
        if h is None or h in seen:
            continue
        seen.add(h)
        keep_p.append(p)
        keep_y.append(y)
    return keep_p, np.asarray(keep_y, dtype=np.int64), len(paths) - len(keep_p)


def make_balanced_split(paths, labels, n_val_per_class=None, n_test_per_class=None,
                        train_per_class=None, seed=SEED, merge_disgusted=False):
    """70/15/15 style balanced split with NO leakage.
    - val and test: exact same count per class (from smallest class if not given).
    - train: undersample large classes to train_per_class (or leave natural if None).
    - Optionally merge disgusted (1) into angry (0) -> 6 classes.
    Returns paths_tr/va/te, y_tr/va/te, class_names, meta dict.
    """
    rng = np.random.RandomState(seed)
    y = np.asarray(labels, dtype=np.int64)
    paths = list(paths)
    class_names = list(CLASSES)
    if merge_disgusted:
        y = y.copy()
        y[y == 1] = 0  # disgusted -> angry
        # remap remaining labels to 0..5 continuous
        mapping = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
        y = np.array([mapping[v] for v in y], dtype=np.int64)
        class_names = ["angry", "fear", "happy", "neutral", "sad", "surprised"]

    n_cls = len(class_names)
    counts = np.bincount(y, minlength=n_cls)
    smallest = int(counts.min())
    if n_val_per_class is None:
        n_val_per_class = max(1, smallest // 10)  # ~10% of smallest
    if n_test_per_class is None:
        n_test_per_class = max(1, smallest // 10)
    # ensure we leave enough for train
    need = n_val_per_class + n_test_per_class
    if smallest < need + 1:
        n_val_per_class = max(1, smallest // 3)
        n_test_per_class = max(1, smallest // 3)
        need = n_val_per_class + n_test_per_class

    idx_by_c = [np.where(y == c)[0] for c in range(n_cls)]
    for c in range(n_cls):
        idx_by_c[c] = rng.permutation(idx_by_c[c])

    va_idx, te_idx, tr_idx = [], [], []
    for c in range(n_cls):
        ix = idx_by_c[c]
        va_idx.extend(ix[:n_val_per_class].tolist())
        te_idx.extend(ix[n_val_per_class:n_val_per_class + n_test_per_class].tolist())
        rest = ix[n_val_per_class + n_test_per_class:]
        if train_per_class is not None and len(rest) > train_per_class:
            rest = rest[:train_per_class]  # undersample
        tr_idx.extend(rest.tolist())

    def _sel(idxs):
        idxs = np.asarray(idxs, dtype=np.int64)
        return [paths[i] for i in idxs], y[idxs]

    p_tr, y_tr = _sel(tr_idx)
    p_va, y_va = _sel(va_idx)
    p_te, y_te = _sel(te_idx)
    meta = dict(
        n_val_per_class=n_val_per_class,
        n_test_per_class=n_test_per_class,
        train_per_class=train_per_class,
        merge_disgusted=merge_disgusted,
        class_names=class_names,
        raw_counts=counts.tolist(),
        train_counts=np.bincount(y_tr, minlength=n_cls).tolist(),
        val_counts=np.bincount(y_va, minlength=n_cls).tolist(),
        test_counts=np.bincount(y_te, minlength=n_cls).tolist(),
    )
    return p_tr, y_tr, p_va, y_va, p_te, y_te, class_names, meta


def compute_metrics_full(y, p, class_names=None):
    """Accuracy + macro + per-class precision/recall/F1 + confusion matrix."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 precision_recall_fscore_support, confusion_matrix)
    names = class_names or CLASSES
    n = len(names)
    labels = list(range(n))
    pr, rc, f1, support = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    return dict(
        acc=float(accuracy_score(y, p)),
        precision=float(precision_score(y, p, average="macro", zero_division=0)),
        recall=float(recall_score(y, p, average="macro", zero_division=0)),
        macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
        per_class=dict(precision=pr.tolist(), recall=rc.tolist(), f1=f1.tolist(), support=support.tolist()),
        cm=cm.tolist(),
        class_names=list(names),
    )


def top_confused_pairs(cm, class_names, k=5):
    """Return list of (count, true_name, pred_name, pct_of_true)."""
    cm = np.asarray(cm)
    pairs = []
    for i in range(cm.shape[0]):
        row_sum = cm[i].sum() or 1
        for j in range(cm.shape[1]):
            if i == j:
                continue
            pairs.append((int(cm[i, j]), class_names[i], class_names[j], 100.0 * cm[i, j] / row_sum))
    pairs.sort(reverse=True)
    return pairs[:k]


def save_history(hist, path):
    """Save training history as JSON (lists of floats)."""
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: [float(v) for v in vals] for k, vals in hist.items()}
    path.write_text(json.dumps(clean, indent=2))


def save_diagnostics(hist, path, title=""):
    """Loss (linear + log), accuracy, val macro-F1, LR. Mark lowest val_loss epoch (display only)."""
    plt = _plt()
    ep = np.arange(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes.ravel()
    ax[0].plot(ep, hist["loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="val")
    if "val_loss" in hist and hist["val_loss"]:
        best = int(np.argmin(hist["val_loss"])) + 1
        ax[0].axvline(best, color="r", ls="--", alpha=0.7, label="best val_loss @%d" % best)
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(ep, hist["loss"], label="train")
    ax[1].plot(ep, hist["val_loss"], label="val")
    ax[1].set_yscale("log")
    ax[1].set_title("Loss (log scale)")
    ax[1].legend()
    ax[2].plot(ep, hist.get("accuracy", hist.get("acc", [])), label="train")
    ax[2].plot(ep, hist.get("val_accuracy", hist.get("val_acc", [])), label="val")
    if "val_f1" in hist:
        ax[2].plot(ep, hist["val_f1"], label="val macro-F1")
    ax[2].set_title("Accuracy / F1")
    ax[2].legend()
    if "lr" in hist:
        ax[3].plot(ep, hist["lr"])
        ax[3].set_title("Learning rate")
    else:
        ax[3].axis("off")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    # print gap warning
    if len(hist.get("loss", [])) > 2 and len(hist.get("val_loss", [])) > 2:
        tr_gap = hist["loss"][-1] - hist["val_loss"][-1]
        print("final train/val loss gap: %.4f (negative => val harder)" % (hist["loss"][-1] - hist["val_loss"][-1]))
        # overfitting heuristic: val_loss rising while train falling over last third
        n = len(hist["loss"])
        if n >= 9:
            mid = n // 3
            tr_down = hist["loss"][-1] < hist["loss"][mid]
            va_up = hist["val_loss"][-1] > hist["val_loss"][mid]
            if tr_down and va_up:
                print("WARNING: possible overfitting (train loss down, val loss up in last third of training)")


def assert_no_early_stopping(root=None):
    """Acceptance check: no EarlyStopping callback usage in project .py files."""
    root = Path(root or ROOT)
    bad = []
    for pth in root.glob("*.py"):
        if pth.name == Path(__file__).name:
            continue
        for i, line in enumerate(pth.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or s.startswith('"""') or s.startswith("'''"):
                continue
            if "callbacks.EarlyStopping" in line or "EarlyStopping(" in line:
                bad.append("%s:%d" % (pth.name, i))
            if "restore_best_weights=True" in line or "restore_best_weights = True" in line:
                bad.append("%s:%d" % (pth.name, i))
    if bad:
        raise SystemExit("Forbidden early-stopping usage found in: " + ", ".join(bad))
    print("OK: no EarlyStopping / restore_best_weights in project sources.")



def make_synthetic_dataset(n_per_class=40, img_size=48, seed=SEED, out_dir=None):
    """Create a tiny synthetic FER-like folder structure for --quick smoke tests.
    Faces are simple geometric patterns so MediaPipe may miss them; features can be random."""
    out_dir = Path(out_dir or (DATA_DIR / "synthetic"))
    rng = np.random.RandomState(seed)
    import cv2
    paths, labels = [], []
    for ci, cname in enumerate(CLASSES):
        d = out_dir / cname
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = np.zeros((img_size, img_size), np.uint8)
            # random "face-like" blob + noise so hashes differ
            cx, cy = rng.randint(12, img_size - 12, 2)
            cv2.circle(img, (cx, cy), rng.randint(8, 16), int(80 + 20 * ci), -1)
            img = np.clip(img.astype(np.int16) + rng.randint(-30, 30, img.shape), 0, 255).astype(np.uint8)
            # class-dependent bright region to give a weak signal
            img[cy - 3:cy + 3, cx - 5:cx + 5] = min(255, 120 + 15 * ci)
            p = d / ("%s_%04d.png" % (cname, i))
            cv2.imwrite(str(p), img)
            paths.append(str(p.resolve()))
            labels.append(ci)
    return paths, np.array(labels, dtype=np.int64)
