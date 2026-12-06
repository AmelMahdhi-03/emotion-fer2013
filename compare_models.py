"""Model comparison (NO probability averaging).

Evaluates each model on the SAME test set and compares them.
Also reports bootstrap confidence intervals on test metrics.

    python compare_models.py
    python compare_models.py --mlp-set lm+bs+hog --pixel-tag mobilenetv2_u20
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import (CLASSES, DATA_DIR, MODELS_DIR, RESULTS_DIR, NumpyMLP, Preprocessor,
                    append_results, compute_metrics_full, ensure_dirs, load_features,
                    save_confusion, save_per_class_bars, top_confused_pairs)


def bootstrap_ci(y, pred, class_names, n=1000, seed=42, alpha=0.05):
    rng = np.random.RandomState(seed)
    y = np.asarray(y); pred = np.asarray(pred)
    n_samples = len(y)
    accs, f1s = [], []
    for _ in range(n):
        idx = rng.randint(0, n_samples, n_samples)
        m = compute_metrics_full(y[idx], pred[idx], class_names)
        accs.append(m["acc"]); f1s.append(m["macro_f1"])
    lo = 100 * alpha / 2; hi = 100 * (1 - alpha / 2)
    return {
        "acc_mean": float(np.mean(accs)), "acc_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
        "f1_mean": float(np.mean(f1s)), "f1_ci": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))],
        "n_bootstrap": n,
    }


def _plot_comparison(rows, class_names, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["name"] for r in rows]
    accs = [r["metrics"]["acc"] for r in rows]
    f1s = [r["metrics"]["macro_f1"] for r in rows]
    x = np.arange(len(labels))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 3 * len(labels)), 4.8))

    axes[0].bar(x - w / 2, accs, w, label="accuracy")
    axes[0].bar(x + w / 2, f1s, w, label="macro-F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Model comparison (same test set)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for i, (a, f) in enumerate(zip(accs, f1s)):
        axes[0].text(i - w / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, f + 0.01, f"{f:.3f}", ha="center", fontsize=8)

    for r in rows:
        axes[1].plot(class_names, r["metrics"]["per_class"]["f1"], marker="o", label=r["name"])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Per-class F1 (comparison)")
    axes[1].set_xticklabels(class_names, rotation=30, ha="right")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp-set", default=None, help="feature set e.g. lm+bs+hog")
    ap.add_argument("--mlp-suffix", default=None)
    ap.add_argument("--pixel-tag", default=None, help="e.g. mobilenetv2_u20 or pixels_cnn")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap samples for CI (0 to disable)")
    args = ap.parse_args()
    ensure_dirs()

    best = {}
    bp = MODELS_DIR / "best_mlp.json"
    if bp.exists():
        best = json.loads(bp.read_text())
    fs = args.mlp_set or best.get("set") or "lm+bs+hog"
    suffix = args.mlp_suffix if args.mlp_suffix is not None else best.get("suffix", "")
    safe = fs.replace("+", "_") + suffix
    pre_path = MODELS_DIR / ("%s_mlp_pre.pkl" % safe)
    mlp_path = MODELS_DIR / ("%s_mlp.npz" % safe)
    if not pre_path.exists() or not mlp_path.exists():
        pre_path = MODELS_DIR / "best_depth_mlp_pre.pkl"
        mlp_path = MODELS_DIR / "best_depth_mlp.npz"
        if not pre_path.exists():
            raise SystemExit("No MLP found. Train one first (train.py or search_depth.py).")

    feats, y, split = load_features()
    te = split == 2
    n_classes = int(y.max()) + 1
    class_names = CLASSES[:n_classes]

    pre = Preprocessor.load(pre_path)
    net = NumpyMLP.load(mlp_path)
    Xte = pre.transform({b: feats[b][te] for b in pre.blocks})
    proba_mlp = net.predict_proba(Xte)

    proba_pix = None
    tag = args.pixel_tag
    if tag is None:
        cands = sorted(RESULTS_DIR.glob("probs_*.npz"))
        if cands:
            tag = cands[-1].stem.replace("probs_", "")
    if tag:
        pp = RESULTS_DIR / ("probs_%s.npz" % tag)
        if pp.exists():
            d = np.load(pp)
            proba_pix = d["proba_te"]
            print("loaded pixel probs from", pp)
        elif tag != "pixels_cnn":
            raise SystemExit("No %s. Run train_transfer.py for that backbone, or use --pixel-tag pixels_cnn." % pp)
    if proba_pix is None:
        from tensorflow import keras
        cnn_path = MODELS_DIR / "pixels_cnn.keras"
        if cnn_path.exists():
            model = keras.models.load_model(cnn_path, compile=False)
            Xp = (feats["pix"][te].astype(np.float32) / 255.0 - 0.5)[..., None]
            proba_pix = model.predict(Xp, batch_size=64, verbose=0)
            tag = "pixels_cnn"
        else:
            raise SystemExit("No pixel model found. Run train.py --models cnn or train_transfer.py first.")

    n = min(len(proba_mlp), len(proba_pix))
    proba_mlp, proba_pix = proba_mlp[:n], proba_pix[:n]
    yt = y[te][:n]

    pred_mlp = proba_mlp.argmax(1)
    pred_pix = proba_pix.argmax(1)
    m_mlp = compute_metrics_full(yt, pred_mlp, class_names)
    m_pix = compute_metrics_full(yt, pred_pix, class_names)

    rows = [
        {"name": f"MLP({safe})", "metrics": m_mlp, "pred": pred_mlp},
        {"name": f"Pixel({tag})", "metrics": m_pix, "pred": pred_pix},
    ]

    print("\n=== Model comparison (same test set, NO averaging) ===")
    print(f"{'Model':<35} {'Acc':>8} {'Macro-F1':>10} {'Precision':>10} {'Recall':>10}")
    for r in rows:
        m = r["metrics"]
        print(f"{r['name']:<35} {m['acc']:>8.4f} {m['macro_f1']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f}")

    best_row = max(rows, key=lambda r: (r["metrics"]["macro_f1"], r["metrics"]["acc"]))
    print(f"\nBest model (by macro-F1): {best_row['name']}")

    if args.bootstrap and args.bootstrap > 0:
        print(f"\nBootstrap 95% CI (n={args.bootstrap}, test set only):")
        for r in rows:
            ci = bootstrap_ci(yt, r["pred"], class_names, n=args.bootstrap)
            r["ci"] = ci
            print(f"  {r['name']}: acc={ci['acc_mean']:.4f} [{ci['acc_ci'][0]:.4f}, {ci['acc_ci'][1]:.4f}]"
                  f"  macro-F1={ci['f1_mean']:.4f} [{ci['f1_ci'][0]:.4f}, {ci['f1_ci'][1]:.4f}]")

    print(f"\n{'Class':<12} " + " ".join([f"{r['name'][:18]:>18}" for r in rows]))
    for i, c in enumerate(class_names):
        vals = " ".join([f"{r['metrics']['per_class']['f1'][i]:>18.4f}" for r in rows])
        print(f"{c:<12} {vals}")

    print("\nTop confusions per model:")
    for r in rows:
        print(f"  {r['name']}: {top_confused_pairs(r['metrics']['cm'], class_names, 5)}")

    save_confusion(yt, pred_mlp, RESULTS_DIR / "cm_compare_mlp.png", rows[0]["name"])
    save_confusion(yt, pred_pix, RESULTS_DIR / "cm_compare_pixel.png", rows[1]["name"])
    save_per_class_bars(yt, pred_mlp, RESULTS_DIR / "perclass_compare_mlp.png", rows[0]["name"])
    save_per_class_bars(yt, pred_pix, RESULTS_DIR / "perclass_compare_pixel.png", rows[1]["name"])
    _plot_comparison(rows, class_names, RESULTS_DIR / "comparison_models.png")

    report = {
        "note": "Models compared on the same test set. No probability averaging. Bootstrap CI computed on test set only.",
        "models": [
            {
                "name": r["name"],
                "accuracy": r["metrics"]["acc"],
                "macro_f1": r["metrics"]["macro_f1"],
                "precision": r["metrics"]["precision"],
                "recall": r["metrics"]["recall"],
                "per_class_f1": dict(zip(class_names, r["metrics"]["per_class"]["f1"])),
                "per_class_recall": dict(zip(class_names, r["metrics"]["per_class"]["recall"])),
                "bootstrap_ci": r.get("ci"),
            }
            for r in rows
        ],
        "best_by_macro_f1": best_row["name"],
    }
    (RESULTS_DIR / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved: results/comparison_models.png, results/comparison_report.json, cm_compare_*.png, perclass_compare_*.png")

    out_rows = []
    for r in rows:
        m = r["metrics"]
        out_rows.append(dict(experiment=f"compare|{r['name']}", features="compare", model=r["name"],
                             dim=0, val_acc=0.0, test_acc=m["acc"], precision=m["precision"], recall=m["recall"],
                             macro_f1=m["macro_f1"], params=0, size_mb=0.0, latency_ms=0.0))
    append_results(out_rows)


if __name__ == "__main__":
    main()
