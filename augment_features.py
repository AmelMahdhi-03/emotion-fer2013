"""Optional step 1b: augment the WEAK classes (train split only) and extract their features.
Does NOT redo the 36k images: reads data/features.npz, writes data/features_aug.npz.
Then:  python train.py --aug

    python augment_features.py                       # classes below 60% of the largest class are topped up
    python augment_features.py --target-ratio 0.8 --max-per-image 8
Augmentations (OpenCV only): horizontal flip, rotation +-12 deg, scale 0.9-1.1, shift, brightness/contrast, blur.
"""
import argparse
import multiprocessing as mp_proc
import os

import cv2
import numpy as np

from common import CLASSES, DATA_DIR, SEED, ensure_dirs, plan_augmentation
from features import FeatureExtractor, ensure_model_file

_EX = None


def _init(model_path, feature_version):
    global _EX
    cv2.setNumThreads(1)
    _EX = FeatureExtractor(model_path, min_conf=0.3, feature_version=feature_version)


def augment(img, rng):
    h, w = img.shape[:2]
    out = cv2.flip(img, 1) if rng.rand() < 0.5 else img
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.9, 1.1))
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * np.array([w, h])
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-20, 20))
    if rng.rand() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def _work(job):
    path, seed = job
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = augment(img, np.random.RandomState(seed))
    f = _EX.extract_dataset_image(img)
    if f is None:
        return None
    return f["lm"], f["bs"], f["hog"], cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--src", default=None, help="source archive (default depends on --feature-version)")
    ap.add_argument("--out", default=None, help="output archive (default depends on --feature-version)")
    ap.add_argument("--target-ratio", type=float, default=0.6)
    ap.add_argument("--target-count", type=int, default=None)
    ap.add_argument("--max-per-image", type=int, default=6)
    ap.add_argument("--reference", choices=["auto", "median", "max"], default="auto")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    if args.src is None:
        args.src = str(DATA_DIR / ("features_v2.npz" if args.feature_version == "v2" else "features.npz"))
    if args.out is None:
        args.out = str(DATA_DIR / ("features_aug_v2.npz" if args.feature_version == "v2"
                                   else "features_aug.npz"))
    ensure_dirs()
    d = np.load(args.src, allow_pickle=False)
    if args.feature_version == "v2" and "feature_version" not in d.files:
        raise SystemExit("v2 source archive is missing feature_version metadata")
    if "feature_version" in d.files and str(d["feature_version"].item()) != args.feature_version:
        raise SystemExit("source archive feature version does not match --feature-version")
    paths, y, split = d["paths"], d["y"], d["split"]
    jobs, counts, target = plan_augmentation(
        y, split, args.target_ratio, args.max_per_image, SEED,
        target_count=args.target_count, reference=args.reference)
    names = list(CLASSES[:len(counts)])
    print("train images per class:", dict(zip(names, counts.tolist())), "| target per class:", target)
    if not jobs:
        raise SystemExit("Nothing to augment (all classes already >= target).")
    print("%d augmented images to create ..." % len(jobs))

    items = [(str(paths[i]), s) for i, s in jobs]
    labels = np.array([y[i] for i, _ in jobs])
    with mp_proc.Pool(args.workers, initializer=_init,
                      initargs=(str(ensure_model_file()), args.feature_version)) as pool:
        it = pool.imap(_work, items, chunksize=16)
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(items))
        except ImportError:
            pass
        res = list(it)

    keep = [i for i, r in enumerate(res) if r is not None]
    lm = np.stack([res[i][0] for i in keep]).astype(np.float32)
    bs = np.stack([res[i][1] for i in keep]).astype(np.float32)
    hog = np.stack([res[i][2] for i in keep]).astype(np.float32)
    pix = np.stack([res[i][3] for i in keep]).astype(np.uint8)
    ya = labels[keep]
    np.savez_compressed(args.out, lm=lm, bs=bs, hog=hog, pix=pix, y=ya,
                        feature_version=np.array(args.feature_version))
    print("kept %d / %d (face found). Added per class:" % (len(keep), len(items)),
          dict(zip(CLASSES, np.bincount(ya, minlength=len(CLASSES)).tolist())))
    print("saved ->", args.out, "\nnext: python train.py --aug")


if __name__ == "__main__":
    main()
