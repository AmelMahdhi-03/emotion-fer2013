"""Task 1: data analysis, deduplication, balanced 70/15/15 split, histograms.

    python prepare_split.py --data /path/to/fer2013
    python prepare_split.py --quick                    # synthetic data for smoke test
    python prepare_split.py --data ... --merge-disgusted
    python prepare_split.py --data ... --train-per-class 800

Outputs:
  results/01_raw_class_distribution.png
  results/02_before_after_split.png
  results/03_train_before_after_balancing.png
  data/split_meta.json, data/split_indices.npz
  (optional) data/features_balanced.npz after feature extraction step
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import (CLASSES, DATA_DIR, RESULTS_DIR, SEED, ensure_dirs, list_images,
                    deduplicate_paths, make_balanced_split, make_synthetic_dataset,
                    image_hash)


def _bar_with_labels(ax, labels, values, title, color=None):
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ymax = max(values) if len(values) else 1
    ax.set_ylim(0, ymax * 1.18 + 1)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01 * ymax, str(int(v)),
                ha="center", va="bottom", fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="FER root (face_* or train/test/<emotion>)")
    ap.add_argument("--quick", action="store_true", help="synthetic tiny dataset")
    ap.add_argument("--train-per-class", type=int, default=None,
                    help="(optional) cap train images per class. Default: None = KEEP ALL images (no undersampling).")
    ap.add_argument("--val-per-class", type=int, default=None,
                    help="fixed number per class for val (overrides --val-ratio)")
    ap.add_argument("--test-per-class", type=int, default=None,
                    help="fixed number per class for test (overrides --test-ratio)")
    ap.add_argument("--val-ratio", type=float, default=None,
                    help="fraction of smallest class for val (e.g. 0.15). Default: ~10%% of smallest class")
    ap.add_argument("--test-ratio", type=float, default=None,
                    help="fraction of smallest class for test (e.g. 0.15). Default: ~10%% of smallest class")
    ap.add_argument("--merge-disgusted", action="store_true",
                    help="ablation: merge disgusted into angry (6 classes)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ensure_dirs()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.quick or args.data is None:
        print("QUICK mode: generating synthetic dataset ...")
        n = 30 if args.quick else 40
        paths, labels = make_synthetic_dataset(n_per_class=n, seed=args.seed)
        data_root = DATA_DIR / "synthetic"
    else:
        paths, labels = list_images(args.data)
        data_root = Path(args.data)

    print("Raw images: %d" % len(paths))
    raw_counts = np.bincount(labels, minlength=len(CLASSES))
    print("Raw class distribution:", dict(zip(CLASSES, raw_counts.tolist())))

    # --- 01 raw histogram -------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bar_with_labels(ax, CLASSES, raw_counts, "01 Raw class distribution (total %d)" % len(paths))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "01_raw_class_distribution.png", dpi=130)
    plt.close(fig)
    print("saved 01_raw_class_distribution.png")

    # --- dedup ------------------------------------------------------------
    paths, labels, n_removed = deduplicate_paths(paths, labels, seed=args.seed)
    print("After hash dedup: %d images (%d near-duplicates removed)" % (len(paths), n_removed))
    dedup_counts = np.bincount(labels, minlength=len(CLASSES))

    # decide val/test size from smallest class
    smallest = int(dedup_counts.min())
    if args.val_per_class is not None:
        n_val = args.val_per_class
    elif args.val_ratio is not None:
        n_val = max(2, int(smallest * args.val_ratio))
    else:
        n_val = max(2, smallest // 7)
    if args.test_per_class is not None:
        n_te = args.test_per_class
    elif args.test_ratio is not None:
        n_te = max(2, int(smallest * args.test_ratio))
    else:
        n_te = max(2, smallest // 7)
    # leave at least a few for train
    while n_val + n_te >= smallest and (n_val > 1 or n_te > 1):
        if n_val >= n_te:
            n_val = max(1, n_val - 1)
        else:
            n_te = max(1, n_te - 1)

    train_cap = args.train_per_class
    if train_cap is None and args.quick:
        train_cap = 20

    p_tr, y_tr, p_va, y_va, p_te, y_te, class_names, meta = make_balanced_split(
        paths, labels,
        n_val_per_class=n_val,
        n_test_per_class=n_te,
        train_per_class=train_cap,
        seed=args.seed,
        merge_disgusted=args.merge_disgusted,
    )
    print("Classes:", class_names)
    print("val per class =", meta["n_val_per_class"], "| test per class =", meta["n_test_per_class"])
    print("train counts:", dict(zip(class_names, meta["train_counts"])))
    print("val   counts:", dict(zip(class_names, meta["val_counts"])))
    print("test  counts:", dict(zip(class_names, meta["test_counts"])))

    # assert balanced val/test
    assert len(set(meta["val_counts"])) == 1, "val not balanced: %s" % meta["val_counts"]
    assert len(set(meta["test_counts"])) == 1, "test not balanced: %s" % meta["test_counts"]

    # --- also keep a natural (stratified, unbalanced) test for reporting ----
    # natural test = the images that landed in test before forced balancing? We store the balanced one
    # and a separate natural hold-out drawn from remaining train pool is overkill; we document both
    # by also saving the pre-undersample train counts.

    # --- 02 before / after split ------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    _bar_with_labels(axes[0], CLASSES, dedup_counts, "After dedup (raw)")
    train_title = "Train (kept all)" if args.train_per_class is None else "Train (after undersample)"
    _bar_with_labels(axes[1], class_names, meta["train_counts"], train_title)
    # stacked val+test
    va_c = np.array(meta["val_counts"])
    te_c = np.array(meta["test_counts"])
    x = np.arange(len(class_names))
    axes[2].bar(x, va_c, label="val")
    axes[2].bar(x, te_c, bottom=va_c, label="test")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(class_names, rotation=30, ha="right")
    axes[2].set_title("Val + Test (balanced)")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)
    for i, (v, t) in enumerate(zip(va_c, te_c)):
        axes[2].text(i, v + t + 0.5, str(int(v + t)), ha="center", fontsize=8)
    fig.suptitle("02 Before / after split")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "02_before_after_split.png", dpi=130)
    plt.close(fig)
    print("saved 02_before_after_split.png")

    # --- 03 train distribution illustration ----------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(class_names))
    w = 0.35
    # map raw counts to current class_names
    if args.merge_disgusted:
        raw_mapped = [dedup_counts[0] + dedup_counts[1]] + [dedup_counts[i] for i in (2, 3, 4, 5, 6)]
    else:
        raw_mapped = dedup_counts.tolist()
    train_label = "train (kept all, no undersampling)" if args.train_per_class is None else "train after undersample"
    ax.bar(x - w / 2, raw_mapped, w, label="raw (after dedup)")
    ax.bar(x + w / 2, meta["train_counts"], w, label=train_label)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_title("03 Train distribution (minority classes augmented later on train only)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "03_train_before_after_balancing.png", dpi=130)
    plt.close(fig)
    print("saved 03_train_before_after_balancing.png")

    # --- save split indices / paths ---------------------------------------
    # store relative to data root when possible
    def _rel(p):
        try:
            return str(Path(p).resolve().relative_to(Path(data_root).resolve()))
        except Exception:
            return str(p)

    split_payload = dict(
        train_paths=np.array([_rel(p) for p in p_tr]),
        val_paths=np.array([_rel(p) for p in p_va]),
        test_paths=np.array([_rel(p) for p in p_te]),
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
        train_abs=np.array(p_tr),
        val_abs=np.array(p_va),
        test_abs=np.array(p_te),
    )
    np.savez_compressed(DATA_DIR / "split_indices.npz", **split_payload)
    meta["data_root"] = str(data_root)
    meta["n_removed_dup"] = n_removed
    meta["seed"] = args.seed
    meta["quick"] = bool(args.quick or args.data is None)
    (DATA_DIR / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print("saved data/split_indices.npz and data/split_meta.json")

    # hash-based overlap check
    def _hashes(ps):
        return set(image_hash(p) for p in ps if image_hash(p) is not None)
    h_tr, h_va, h_te = _hashes(p_tr), _hashes(p_va), _hashes(p_te)
    assert h_tr.isdisjoint(h_va) and h_tr.isdisjoint(h_te) and h_va.isdisjoint(h_te), \
        "Overlap between train/val/test hashes!"
    print("OK: no hash overlap between train / val / test")
    print("Done. Next: extract features on this split (or use prepare_split --quick + synthetic features).")


if __name__ == "__main__":
    main()
