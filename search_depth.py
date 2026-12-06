"""Task 4: find best number of layers via CV on TRAIN only (fixed epoch budget).

    python search_depth.py --quick
    python search_depth.py --model mlp --trials 20
    python search_depth.py --model cnn --trials 10
    python search_depth.py --model transfer --trials 6

Uses Optuna when available; falls back to a small grid. Objective = mean val macro-F1
(3-fold stratified CV on the train split only). No test-set peeking.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import (CLASSES, DATA_DIR, MODELS_DIR, RESULTS_DIR, SEED, Preprocessor,
                    compute_metrics, ensure_dirs, file_mb, latency_ms, load_features,
                    save_history)


def _cv_splits(y, n_folds=3, seed=SEED):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def eval_mlp_trial(X, y, widths, dropout, epochs, folds, n_classes):
    from kmodels import build_mlp, fit_keras
    scores = []
    for tr_idx, va_idx in folds:
        model = build_mlp(X.shape[1], widths=widths, dropout=dropout, n_classes=n_classes)
        fit_keras(model, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx],
                  epochs=epochs, batch=64, cw_power=0.0, lr_schedule="plateau",
                  loss="cce", label_smoothing=0.1, verbose=0, n_classes=n_classes)
        pred = model.predict(X[va_idx], verbose=0).argmax(1)
        scores.append(compute_metrics(y[va_idx], pred)["macro_f1"])
        del model
    return float(np.mean(scores)), float(np.std(scores))


def eval_cnn_trial(Xp, y, n_blocks, convs, dropout, epochs, folds, n_classes, img_size):
    from kmodels import build_cnn, fit_keras
    scores = []
    for tr_idx, va_idx in folds:
        model = build_cnn(n_classes=n_classes, img_size=img_size, n_blocks=n_blocks,
                          convs_per_block=convs, dropout=dropout)
        fit_keras(model, Xp[tr_idx], y[tr_idx], Xp[va_idx], y[va_idx],
                  epochs=epochs, batch=32, cw_power=0.0, lr_schedule="plateau",
                  loss="cce", label_smoothing=0.1, verbose=0, n_classes=n_classes)
        pred = model.predict(Xp[va_idx], batch_size=64, verbose=0).argmax(1)
        scores.append(compute_metrics(y[va_idx], pred)["macro_f1"])
        del model
    return float(np.mean(scores)), float(np.std(scores))


def eval_transfer_trial(Xp3, y, backbone, unfreeze, epochs_head, epochs_ft, folds, n_classes, img_size):
    from kmodels import build_transfer, fit_keras
    scores = []
    for tr_idx, va_idx in folds:
        model, base = build_transfer(backbone=backbone, img_size=img_size, n_classes=n_classes,
                                     freeze_backbone=True, unfreeze_last=0)
        # phase 1: head only
        fit_keras(model, Xp3[tr_idx], y[tr_idx], Xp3[va_idx], y[va_idx],
                  epochs=epochs_head, batch=16, lr=1e-3, cw_power=0.0, lr_schedule="plateau",
                  loss="cce", label_smoothing=0.1, verbose=0, n_classes=n_classes)
        # phase 2: unfreeze
        if unfreeze > 0:
            for layer in base.layers[-unfreeze:]:
                layer.trainable = True
            fit_keras(model, Xp3[tr_idx], y[tr_idx], Xp3[va_idx], y[va_idx],
                      epochs=epochs_ft, batch=16, lr=1e-4, cw_power=0.0, lr_schedule="plateau",
                      loss="cce", label_smoothing=0.1, verbose=0, n_classes=n_classes)
        pred = model.predict(Xp3[va_idx], batch_size=32, verbose=0).argmax(1)
        scores.append(compute_metrics(y[va_idx], pred)["macro_f1"])
        del model, base
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn", "transfer"])
    ap.add_argument("--set", default="lm+bs+hog")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backbone", default="mobilenetv2", choices=["mobilenetv2", "efficientnetb0"])
    args = ap.parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 3)
        args.trials = min(args.trials, 4)
        args.folds = 2

    ensure_dirs()
    feats, y, split = load_features()
    tr = split == 0
    ytr = y[tr]
    n_classes = int(y.max()) + 1
    folds = _cv_splits(ytr, n_folds=args.folds, seed=SEED)
    results = []

    if args.model == "mlp":
        blocks = args.set.split("+")
        sub = {b: feats[b][tr] for b in blocks}
        pre = Preprocessor(blocks).fit(sub)
        X = pre.transform(sub)
        space = []
        for n_layers in range(1, 7):
            for w in (128, 256, 512):
                for do in (0.2, 0.3, 0.5):
                    space.append(dict(n_layers=n_layers, width=w, dropout=do,
                                      widths=tuple([w] * n_layers)))
        rng = np.random.RandomState(SEED)
        idx = rng.permutation(len(space))[:args.trials]
        print("MLP depth search: %d trials, %d-fold CV, %d epochs each" % (len(idx), args.folds, args.epochs))
        for i, j in enumerate(idx):
            cfg = space[j]
            t0 = time.time()
            mean_f1, std_f1 = eval_mlp_trial(X, ytr, cfg["widths"], cfg["dropout"],
                                             args.epochs, folds, n_classes)
            # param count approx
            from kmodels import build_mlp
            m = build_mlp(X.shape[1], widths=cfg["widths"], dropout=cfg["dropout"], n_classes=n_classes)
            n_params = int(m.count_params())
            n_hidden, _ = (len(cfg["widths"]), 0)
            del m
            row = dict(arch="mlp", n_layers=cfg["n_layers"], width=cfg["width"], dropout=cfg["dropout"],
                       params=n_params, cv_macro_f1=mean_f1, cv_std=std_f1,
                       seconds=round(time.time() - t0, 1))
            results.append(row)
            print("  [%d/%d] layers=%d width=%d drop=%.1f  F1=%.4f±%.4f  params=%d  (%.0fs)"
                  % (i + 1, len(idx), cfg["n_layers"], cfg["width"], cfg["dropout"],
                     mean_f1, std_f1, n_params, row["seconds"]))

    elif args.model == "cnn":
        Xp = (feats["pix"][tr].astype(np.float32) / 255.0 - 0.5)[..., None]
        img_size = Xp.shape[1]
        space = []
        for n_blocks in (2, 3, 4, 5):
            for convs in (1, 2):
                for do in (0.2, 0.3, 0.4):
                    space.append(dict(n_blocks=n_blocks, convs=convs, dropout=do))
        rng = np.random.RandomState(SEED)
        idx = rng.permutation(len(space))[:args.trials]
        print("CNN depth search: %d trials, %d-fold CV, %d epochs" % (len(idx), args.folds, args.epochs))
        for i, j in enumerate(idx):
            cfg = space[j]
            t0 = time.time()
            mean_f1, std_f1 = eval_cnn_trial(Xp, ytr, cfg["n_blocks"], cfg["convs"], cfg["dropout"],
                                             args.epochs, folds, n_classes, img_size)
            from kmodels import build_cnn, count_cnn_layers
            m = build_cnn(n_classes=n_classes, img_size=img_size, n_blocks=cfg["n_blocks"],
                          convs_per_block=cfg["convs"], dropout=cfg["dropout"])
            n_params = int(m.count_params())
            n_conv, n_dense, n_tot = count_cnn_layers(m)
            del m
            row = dict(arch="cnn", n_blocks=cfg["n_blocks"], convs_per_block=cfg["convs"],
                       dropout=cfg["dropout"], n_conv=n_conv, n_dense=n_dense, n_layers=n_tot,
                       params=n_params, cv_macro_f1=mean_f1, cv_std=std_f1,
                       seconds=round(time.time() - t0, 1))
            results.append(row)
            print("  [%d/%d] blocks=%d convs=%d drop=%.1f  F1=%.4f±%.4f  params=%d  (%.0fs)"
                  % (i + 1, len(idx), cfg["n_blocks"], cfg["convs"], cfg["dropout"],
                     mean_f1, std_f1, n_params, row["seconds"]))

    else:  # transfer
        img_size = 96
        pix = feats["pix"][tr]
        # resize to img_size and stack to 3ch
        import cv2
        Xp3 = np.zeros((len(pix), img_size, img_size, 3), np.float32)
        for i in range(len(pix)):
            g = cv2.resize(pix[i], (img_size, img_size), interpolation=cv2.INTER_AREA)
            Xp3[i] = np.stack([g, g, g], -1)
        # K in {0, 20, 50} — skip "all" on CPU
        space = [dict(unfreeze=k) for k in (0, 20, 50)]
        if args.quick:
            space = space[:2]
        print("Transfer (%s) search: unfreeze candidates %s" % (args.backbone, [s["unfreeze"] for s in space]))
        for i, cfg in enumerate(space[:args.trials]):
            t0 = time.time()
            mean_f1, std_f1 = eval_transfer_trial(
                Xp3, ytr, args.backbone, cfg["unfreeze"],
                epochs_head=max(1, args.epochs // 2), epochs_ft=max(1, args.epochs // 2),
                folds=folds, n_classes=n_classes, img_size=img_size)
            row = dict(arch="transfer_%s" % args.backbone, unfreeze=cfg["unfreeze"],
                       params=-1, cv_macro_f1=mean_f1, cv_std=std_f1,
                       seconds=round(time.time() - t0, 1))
            results.append(row)
            print("  unfreeze=%d  F1=%.4f±%.4f  (%.0fs)" % (cfg["unfreeze"], mean_f1, std_f1, row["seconds"]))

    # table
    import pandas as pd
    df = pd.DataFrame(results)
    out_csv = RESULTS_DIR / ("depth_search_%s.csv" % args.model)
    df.to_csv(out_csv, index=False)
    print("\n" + df.to_string(index=False))
    print("saved", out_csv)

    if len(df) == 0:
        return
    best = df.loc[df["cv_macro_f1"].idxmax()]
    print("\nBest architecture = %s with score %.4f ± %.4f"
          % (best.to_dict(), best["cv_macro_f1"], best["cv_std"]))
    if args.model == "mlp":
        print("Best architecture = MLP with %d layers (width %s), P=%s params"
              % (int(best["n_layers"]), best["width"], best["params"]))
    elif args.model == "cnn":
        print("Best architecture = CNN with %d conv blocks (%s total layers), P=%s params"
              % (int(best["n_blocks"]), best.get("n_layers", "?"), best["params"]))
    else:
        print("Best architecture = transfer %s unfreeze=%s" % (args.backbone, best["unfreeze"]))

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if args.model == "mlp":
        ax = axes[0]
        for w in sorted(df["width"].unique()):
            sub = df[df["width"] == w]
            ax.errorbar(sub["n_layers"], sub["cv_macro_f1"], yerr=sub["cv_std"],
                        marker="o", label="width=%d" % w)
        ax.set_xlabel("number of hidden layers")
        ax.set_ylabel("CV macro-F1")
        ax.legend()
        ax.set_title("MLP: depth vs F1")
        axes[1].scatter(df["params"], df["cv_macro_f1"], c=df["n_layers"], cmap="viridis")
        axes[1].set_xlabel("parameters")
        axes[1].set_ylabel("CV macro-F1")
        axes[1].set_title("MLP: params vs F1")
    elif args.model == "cnn":
        axes[0].errorbar(df["n_blocks"], df["cv_macro_f1"], yerr=df["cv_std"], fmt="o-")
        axes[0].set_xlabel("conv blocks")
        axes[0].set_ylabel("CV macro-F1")
        axes[0].set_title("CNN: blocks vs F1")
        axes[1].scatter(df["params"], df["cv_macro_f1"])
        axes[1].set_xlabel("parameters")
        axes[1].set_title("CNN: params vs F1")
    else:
        axes[0].errorbar(df["unfreeze"], df["cv_macro_f1"], yerr=df["cv_std"], fmt="o-")
        axes[0].set_xlabel("unfrozen backbone layers")
        axes[0].set_ylabel("CV macro-F1")
        axes[0].set_title("Transfer: unfreeze vs F1")
        axes[1].axis("off")
    for a in axes:
        a.grid(alpha=0.3)
    # mark best
    axes[0].axhline(best["cv_macro_f1"], color="r", ls="--", alpha=0.5)
    fig.suptitle("04 Depth vs F1 (%s)" % args.model)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "04_depth_vs_f1.png", dpi=130)
    plt.close(fig)
    print("saved 04_depth_vs_f1.png")

    # retrain best on full train, eval on val+test once
    print("\nRetraining best on full train split ...")
    va, te = split == 1, split == 2
    if args.model == "mlp":
        from kmodels import build_mlp, fit_keras, keras_to_numpy
        blocks = args.set.split("+")
        pre = Preprocessor(blocks).fit({b: feats[b][tr] for b in blocks})
        Xtr = pre.transform({b: feats[b][tr] for b in blocks})
        Xva = pre.transform({b: feats[b][va] for b in blocks})
        Xte = pre.transform({b: feats[b][te] for b in blocks})
        widths = tuple([int(best["width"])] * int(best["n_layers"]))
        model = build_mlp(pre.dim, widths=widths, dropout=float(best["dropout"]), n_classes=n_classes)
        hist = fit_keras(model, Xtr, y[tr], Xva, y[va], epochs=args.epochs * 2,
                         cw_power=0.0, lr_schedule="plateau", loss="cce", label_smoothing=0.1,
                         verbose=2, n_classes=n_classes)
        pred_te = model.predict(Xte, verbose=0).argmax(1)
        m = compute_metrics(y[te], pred_te)
        print("Final test macro-F1=%.4f acc=%.4f" % (m["macro_f1"], m["acc"]))
        model.save(MODELS_DIR / "best_depth_mlp.keras")
        keras_to_numpy(model).save(MODELS_DIR / "best_depth_mlp.npz")
        pre.save(MODELS_DIR / "best_depth_mlp_pre.pkl")
        save_history(hist, RESULTS_DIR / "hist_best_depth_mlp.json")
    print("Done.")


if __name__ == "__main__":
    main()
