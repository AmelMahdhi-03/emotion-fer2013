"""Task 3: transfer learning (MobileNetV2 / EfficientNetB0) — two fixed-epoch phases.

    python train_transfer.py --backbone mobilenetv2
    python train_transfer.py --quick --backbone mobilenetv2
    python train_transfer.py --backbone efficientnetb0 --img-size 96

Phase 1: train head with frozen backbone.
Phase 2: fine-tune last K layers with low LR.
CPU-only: prefer 96px, small batch, limited unfreeze.
"""
import argparse
import json

import cv2
import numpy as np

from common import (CLASSES, DATA_DIR, MODELS_DIR, RESULTS_DIR, SEED, append_results,
                    compute_metrics_full, detect_device, ensure_dirs, file_mb, latency_ms,
                    load_features, save_confusion, save_diagnostics, save_history,
                    save_per_class_bars, top_confused_pairs)


def resize_stack(pix, size):
    """(N,H,W) uint8 gray -> (N,size,size,3) float32 0-255 (preprocess inside model)."""
    out = np.zeros((len(pix), size, size, 3), np.float32)
    for i in range(len(pix)):
        g = cv2.resize(pix[i], (size, size), interpolation=cv2.INTER_AREA)
        out[i] = np.stack([g, g, g], -1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv2", choices=["mobilenetv2", "efficientnetb0"])
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--epochs-head", type=int, default=15)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--unfreeze", type=int, default=30, help="last K backbone layers to fine-tune")
    ap.add_argument("--batch", type=int, default=None, help="batch size (default: auto; use 32 for RTX 3050 6GB)")
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--balance-power", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--loss", default="cce", choices=["cce", "focal"])
    ap.add_argument("--early-stopping", action="store_true")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs_head = 2
        args.epochs_ft = 2
        args.unfreeze = min(args.unfreeze, 10)

    ensure_dirs()
    from kmodels import build_transfer, fit_keras, freeze_batchnorm, enable_mixed_precision
    enable_mixed_precision(args.mixed_precision)
    has_gpu, batch_auto, _ = detect_device()
    batch = args.batch or max(8, batch_auto // 2)  # transfer is heavier
    print("device: %s  batch=%d  img=%d" % ("GPU" if has_gpu else "CPU", batch, args.img_size))

    feats, y, split = load_features()
    tr, va, te = split == 0, split == 1, split == 2
    n_classes = int(y.max()) + 1
    class_names = CLASSES[:n_classes]
    print("train/val/test = %d/%d/%d  classes=%d" % (tr.sum(), va.sum(), te.sum(), n_classes))

    Xp = resize_stack(feats["pix"], args.img_size)
    Xtr, Xva, Xte = Xp[tr], Xp[va], Xp[te]
    ytr, yva, yte = y[tr], y[va], y[te]

    tag = "%s_u%d" % (args.backbone, args.unfreeze)
    print("\n=== phase 1: frozen backbone (%s) ===" % args.backbone)
    try:
        model, base = build_transfer(backbone=args.backbone, img_size=args.img_size,
                                     n_classes=n_classes, freeze_backbone=True, unfreeze_last=0)
    except Exception as e:
        print("ERROR loading ImageNet weights:", e)
        print("If download failed, retry with network or place weights in Keras cache.")
        raise

    hist1 = fit_keras(model, Xtr, ytr, Xva, yva, epochs=args.epochs_head, batch=batch, lr=args.lr_head,
                      cw_power=args.balance_power, lr_schedule="plateau", loss=args.loss,
                      label_smoothing=args.label_smoothing, verbose=2, n_classes=n_classes,
                      early_stopping=args.early_stopping, patience=args.patience)
    save_history(hist1, RESULTS_DIR / ("hist_%s_phase1.json" % tag))

    print("\n=== phase 2: fine-tune last %d layers (BN frozen) ===" % args.unfreeze)
    if args.unfreeze > 0:
        for layer in base.layers[-args.unfreeze:]:
            layer.trainable = True
        freeze_batchnorm(base)  # keep BatchNorm frozen for stability
        hist2 = fit_keras(model, Xtr, ytr, Xva, yva, epochs=args.epochs_ft, batch=batch, lr=args.lr_ft,
                          cw_power=args.balance_power, lr_schedule="plateau", loss=args.loss,
                          label_smoothing=args.label_smoothing, verbose=2, n_classes=n_classes,
                          early_stopping=args.early_stopping, patience=args.patience)
        # merge histories
        hist = {k: hist1.get(k, []) + hist2.get(k, []) for k in set(hist1) | set(hist2)}
    else:
        hist = hist1

    save_diagnostics(hist, RESULTS_DIR / ("diag_%s.png" % tag), tag)
    save_history(hist, RESULTS_DIR / ("hist_%s.json" % tag))
    path = MODELS_DIR / ("%s.keras" % tag)
    model.save(path)

    pred_te = model.predict(Xte, batch_size=batch, verbose=0).argmax(1)
    pred_va = model.predict(Xva, batch_size=batch, verbose=0).argmax(1)
    m = compute_metrics_full(yte, pred_te, class_names)
    val_acc = float((pred_va == yva).mean())
    print("val_acc %.4f | test acc %.4f | macro-F1 %.4f" % (val_acc, m["acc"], m["macro_f1"]))
    print("top confusions:", top_confused_pairs(m["cm"], class_names, 5))
    save_confusion(yte, pred_te, RESULTS_DIR / ("cm_%s.png" % tag), tag)
    save_per_class_bars(yte, pred_te, RESULTS_DIR / ("perclass_%s.png" % tag), tag)

    lat = latency_ms(lambda a: model(a, training=False), Xte[:1], n=10, warmup=2, repeats=2)
    row = dict(experiment=tag, features="pixels_rgb", model=args.backbone, dim=args.img_size ** 2 * 3,
               val_acc=val_acc, test_acc=m["acc"], precision=m["precision"], recall=m["recall"],
               macro_f1=m["macro_f1"], params=int(model.count_params()),
               size_mb=round(file_mb(path), 3), latency_ms=round(lat, 4))
    df = append_results([row])
    print(df.tail(3).to_string(index=False))
    # also dump probs for ensemble
    np.savez_compressed(RESULTS_DIR / ("probs_%s.npz" % tag),
                        proba_te=model.predict(Xte, batch_size=batch, verbose=0),
                        proba_va=model.predict(Xva, batch_size=batch, verbose=0),
                        y_te=yte, y_va=yva)


if __name__ == "__main__":
    main()
