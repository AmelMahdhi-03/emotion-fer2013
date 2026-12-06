"""Grouped 5-fold CV for Phase 1. Test split (split == 2) is never loaded for CV."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import (CLASSES, DATA_DIR, RESULTS_DIR, SEED, Preprocessor,
                    ensure_dirs, load_features)

MACRO_GAIN_THRESHOLD = 0.01
MAX_CLASS_F1_LOSS = 0.03
MIN_TRAIN_CLASS_RATIO = 0.10
BOOTSTRAP_REPLICATES = 2000
_AUG_WORKER = {}


def _init_aug_worker(model_path, paths, labels, feature_version):
    global _AUG_WORKER
    cv2.setNumThreads(1)
    from features import FeatureExtractor
    _AUG_WORKER = {
        "extractor": FeatureExtractor(model_path, min_conf=0.3, feature_version=feature_version),
        "paths": paths,
        "labels": labels,
    }


def _augment_image(img, rng):
    h, w = img.shape[:2]
    out_img = cv2.flip(img, 1) if rng.rand() < 0.5 else img
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.9, 1.1))
    matrix[:, 2] += rng.uniform(-0.05, 0.05, 2) * np.array([w, h])
    out_img = cv2.warpAffine(out_img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out_img = cv2.convertScaleAbs(out_img, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-20, 20))
    if rng.rand() < 0.3:
        out_img = cv2.GaussianBlur(out_img, (3, 3), 0)
    return out_img


def _augment_worker(job):
    source_global, aug_seed = job
    path = str(_AUG_WORKER["paths"][source_global])
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = _augment_image(img, np.random.RandomState(aug_seed))
    features = _AUG_WORKER["extractor"].extract_dataset_image(img)
    if features is None:
        return None
    return (source_global, features["lm"], features["bs"], features["hog"],
            cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA),
            _AUG_WORKER["labels"][source_global])


def generate_aug_archive(src, out, target_ratio, max_per_image, workers, feature_version):
    """Generate a new train+val augmentation archive once, with global source_idx.

    The test split is excluded. This function never overwrites src or an existing archive.
    """
    import multiprocessing as mp
    from features import ensure_model_file

    src = Path(src)
    out = Path(out)
    if out.resolve() in {src.resolve(), (DATA_DIR / "features_aug.npz").resolve()}:
        raise SystemExit("Refusing to overwrite the source or the protected legacy archive")
    if out.exists():
        raise SystemExit("Refusing to overwrite existing archive: %s" % out)

    d = np.load(src, allow_pickle=False)
    if feature_version == "v2" and "feature_version" not in d.files:
        raise SystemExit("v2 source archive is missing feature_version metadata")
    if "feature_version" in d.files and str(d["feature_version"].item()) != feature_version:
        raise SystemExit("source archive feature version does not match --feature-version")
    y, split, paths = d["y"], d["split"], d["paths"]
    pool = np.flatnonzero((split == 0) | (split == 1))
    counts = np.bincount(y[pool], minlength=len(CLASSES))
    target = int(target_ratio * float(counts[counts > 0].max()))

    rng = np.random.RandomState(SEED)
    jobs = []
    for c in range(len(CLASSES)):
        idx = pool[y[pool] == c]
        need = target - len(idx)
        if need <= 0 or len(idx) == 0:
            continue
        n_each = min(max_per_image, int(np.ceil(need / len(idx))))
        for source_global in np.tile(idx, n_each)[:need]:
            jobs.append((int(source_global), int(rng.randint(0, 2**31 - 1))))

    with mp.Pool(workers, initializer=_init_aug_worker,
                 initargs=(str(ensure_model_file()), paths, y, feature_version)) as pool:
        results = list(pool.imap(_augment_worker, jobs, chunksize=16))

    kept = [r for r in results if r is not None]
    if not kept:
        raise SystemExit("No augmented faces extracted")
    source_idx = np.asarray([r[0] for r in kept], dtype=np.int64)
    lm = np.stack([r[1] for r in kept]).astype(np.float32)
    bs = np.stack([r[2] for r in kept]).astype(np.float32)
    hog = np.stack([r[3] for r in kept]).astype(np.float32)
    pix = np.stack([r[4] for r in kept]).astype(np.uint8)
    ya = np.asarray([r[5] for r in kept], dtype=np.int64)
    np.savez_compressed(out, lm=lm, bs=bs, hog=hog, pix=pix, y=ya, source_idx=source_idx,
                        feature_version=np.array(feature_version))
    print("saved", out, "rows", len(ya), "source_idx", len(source_idx))


def cv_splits(pool_source_idx, y_pool, folds):
    from sklearn.model_selection import StratifiedGroupKFold
    groups = pool_source_idx
    skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y_pool)), y_pool, groups))


def evaluate_variant(feats, y, pool, aug, folds, widths, dropout, epochs, only_fold=None):
    from kmodels import build_mlp, fit_keras
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    blocks = ("lm", "bs", "hog")
    fold_splits = cv_splits(pool, y, folds)
    if only_fold is None:
        selected_folds = enumerate(fold_splits, 1)
    else:
        if not 0 <= only_fold < len(fold_splits):
            raise ValueError("only_fold must be between 0 and %d" % (len(fold_splits) - 1))
        selected_folds = [(only_fold + 1, fold_splits[only_fold])]
    pred = np.full(len(y), -1, dtype=np.int64)
    fold_scores = []

    for fold, (tr_pos, va_pos) in selected_folds:
        tr_sources = pool[tr_pos]
        tr_feats = {b: feats[b][tr_sources] for b in blocks}
        tr_y = y[tr_pos]

        if aug is not None:
            keep = np.isin(aug["source_idx"], tr_sources)
            copy_sources = aug["source_idx"][keep]
            assert np.all(np.isin(copy_sources, tr_sources)), \
                "fold %d includes an augmented copy from outside its training sources" % fold
            if keep.any():
                tr_feats = {b: np.concatenate([tr_feats[b], aug[b][keep]]) for b in blocks}
                tr_y = np.concatenate([tr_y, aug["y"][keep]])

        class_counts = np.bincount(tr_y, minlength=len(CLASSES))
        max_count = int(class_counts.max())
        min_max_ratio = float(class_counts.min() / max_count) if max_count else 0.0
        print("  fold %d/%d train class counts %s | min/max %.3f" %
              (fold, folds, dict(zip(CLASSES, class_counts.tolist())), min_max_ratio))
        if aug is not None:
            assert min_max_ratio >= MIN_TRAIN_CLASS_RATIO, \
                "fold %d train min/max class ratio %.3f is below %.2f" % (
                    fold, min_max_ratio, MIN_TRAIN_CLASS_RATIO)

        va_sources = pool[va_pos]
        va_feats = {b: feats[b][va_sources] for b in blocks}

        pre = Preprocessor(list(blocks)).fit(tr_feats)
        Xtr = pre.transform(tr_feats)
        Xva = pre.transform(va_feats)
        model = build_mlp(Xtr.shape[1], widths=widths, dropout=dropout, n_classes=len(CLASSES))
        fit_keras(model, Xtr, tr_y, Xva, y[va_pos], epochs=epochs, batch=64,
                  cw_power=0.5, lr_schedule="plateau", loss="cce",
                  label_smoothing=0.1, verbose=0, n_classes=len(CLASSES))
        fold_pred = model.predict(Xva, verbose=0).argmax(1)
        pred[va_pos] = fold_pred

        macro = float(f1_score(y[va_pos], fold_pred, average="macro",
                               labels=range(7), zero_division=0))
        per_f1 = precision_recall_fscore_support(
            y[va_pos], fold_pred, labels=range(7), zero_division=0)[2]
        fold_scores.append((macro, per_f1))
        print("  fold %d/%d macro-F1 %.4f" % (fold, folds, macro))
        del model

    if only_fold is None and np.any(pred < 0):
        raise RuntimeError("Missing out-of-fold predictions")
    return pred, fold_scores


def bootstrap_ci(y_true, pred_base, pred_aug, replicates):
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    macro_diff = np.empty(replicates, dtype=np.float64)
    for i in range(replicates):
        sample = rng.integers(0, n, size=n)
        base = float(f1_score(y_true[sample], pred_base[sample],
                              average="macro", labels=range(7), zero_division=0))
        aug = float(f1_score(y_true[sample], pred_aug[sample],
                             average="macro", labels=range(7), zero_division=0))
        macro_diff[i] = aug - base
    lo, hi = np.percentile(macro_diff, [2.5, 97.5])
    return float(lo), float(hi), macro_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-aug-archive", metavar="OUT")
    ap.add_argument("--feature-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--aug-archive", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--target-ratio", type=float, default=0.6)
    ap.add_argument("--max-per-image", type=int, default=6)
    ap.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-fold", type=int, choices=range(5),
                    help="run only this zero-based fold (0-4); skips aggregate bootstrap/retention")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPLICATES)
    args = ap.parse_args()
    if args.src is None:
        args.src = str(DATA_DIR / ("features_v2.npz" if args.feature_version == "v2" else "features.npz"))
    if args.aug_archive is None:
        args.aug_archive = str(DATA_DIR / ("features_aug_v2.npz" if args.feature_version == "v2"
                                           else "features_aug_phase1.npz"))

    if args.only_fold is not None and args.folds != 5:
        ap.error("--only-fold requires --folds 5")

    if args.generate_aug_archive:
        generate_aug_archive(args.src, args.generate_aug_archive, args.target_ratio,
                             args.max_per_image, args.workers, args.feature_version)
        return

    ensure_dirs()
    feats, y, split = load_features(args.src, feature_version=args.feature_version)
    pool = np.flatnonzero((split == 0) | (split == 1))
    y_pool = y[pool]

    aug_path = Path(args.aug_archive)
    if not aug_path.exists():
        raise SystemExit("Missing %s; run --generate-aug-archive OUT first" % aug_path)
    ad = np.load(aug_path, allow_pickle=False)
    required = {"lm", "bs", "hog", "pix", "y", "source_idx"}
    if not required.issubset(set(ad.files)):
        raise SystemExit("Augmented archive lacks required keys: %s" % sorted(required - set(ad.files)))

    aug = {k: ad[k] for k in ("lm", "bs", "hog", "pix", "y", "source_idx")}
    if np.any(aug["source_idx"] >= len(y)):
        raise SystemExit("source_idx outside source feature archive")
    if np.any(split[aug["source_idx"]] == 2):
        raise SystemExit("Augmented archive contains test sources")
    if "feature_version" in ad.files and str(ad["feature_version"].item()) != args.feature_version:
        raise SystemExit("augmented archive feature version does not match --feature-version")
    if args.feature_version == "v2" and "feature_version" not in ad.files:
        raise SystemExit("v2 augmented archive is missing feature_version metadata")

    widths = (512, 256, 128)
    dropout = 0.3
    print("Phase 1: train+val pool=%d, test excluded=%d, folds=%d" %
          (len(pool), int((split == 2).sum()), args.folds))

    pred_base, base_fold = evaluate_variant(feats, y_pool, pool, None,
                                             args.folds, widths, dropout, args.epochs,
                                             only_fold=args.only_fold)
    pred_aug, aug_fold = evaluate_variant(feats, y_pool, pool,
                                           aug, args.folds, widths, dropout, args.epochs,
                                           only_fold=args.only_fold)

    if args.only_fold is not None:
        print("single-fold diagnostic only; bootstrap CI and retention are not computed")
        return

    base_macro = np.asarray([x[0] for x in base_fold])
    aug_macro = np.asarray([x[0] for x in aug_fold])
    base_per = np.vstack([x[1] for x in base_fold])
    aug_per = np.vstack([x[1] for x in aug_fold])

    mean_gain = float((aug_macro - base_macro).mean())
    mean_per_class_change = (aug_per - base_per).mean(axis=0)
    mean_per_class_loss = -mean_per_class_change
    ci_lo, ci_hi, _ = bootstrap_ci(y_pool, pred_base, pred_aug, args.bootstrap)

    retained = (ci_lo > 0
                and mean_gain > MACRO_GAIN_THRESHOLD
                and float(mean_per_class_loss.max()) <= MAX_CLASS_F1_LOSS)

    result = {
        "seed": SEED,
        "folds": args.folds,
        "pool_size": int(len(pool)),
        "test_rows_excluded": int((split == 2).sum()),
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_method": "approximate percentile CI on paired out-of-fold row predictions",
        "thresholds": {"mean_macro_gain_gt": MACRO_GAIN_THRESHOLD,
                       "ci_excludes_zero": True,
                       "max_mean_per_class_f1_loss": MAX_CLASS_F1_LOSS},
        "mean_macro_gain": mean_gain,
        "bootstrap_macro_gain_ci95": [ci_lo, ci_hi],
        "mean_per_class_f1_base": base_per.mean(axis=0).tolist(),
        "mean_per_class_f1_aug": aug_per.mean(axis=0).tolist(),
        "mean_per_class_f1_change_aug_minus_base": mean_per_class_change.tolist(),
        "retained": bool(retained),
        "class_names": CLASSES,
    }

    out = RESULTS_DIR / "p1_cv_bootstrap.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("bootstrap CI is approximate")
    print("retained:", retained)


if __name__ == "__main__":
    main()
