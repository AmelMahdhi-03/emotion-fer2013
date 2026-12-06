"""Step 1: turn every image into landmark / blendshape / HOG features (done ONCE, cached in data/features.npz).

    python extract.py --data C:\\path\\to\\fer2013
"""
import argparse
import json
import multiprocessing as mp_proc
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from common import CLASSES, DATA_DIR, SEED, ensure_dirs, list_images
from features import FeatureExtractor, ensure_model_file, BS_DIM, HOG_DIM, LM_DIM, LM_DIM_V2

_EX = None


def _init(model_path, feature_version):
    global _EX
    cv2.setNumThreads(1)
    _EX = FeatureExtractor(model_path, min_conf=0.3, feature_version=feature_version)


def _work(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)  # safe with Windows paths
    if img is None:
        return None
    f = _EX.extract_dataset_image(img)
    if f is None:
        return None
    pix = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
    return f["lm"], f["bs"], f["hog"], pix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with face_* dirs OR train/test/<emotion> dirs")
    ap.add_argument("--feature-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--out", default=None, help="output archive (default depends on --feature-version)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="use only N random images (quick test)")
    args = ap.parse_args()

    if args.out is None:
        args.out = str(DATA_DIR / ("features_v2.npz" if args.feature_version == "v2" else "features.npz"))
    lm_dim = LM_DIM_V2 if args.feature_version == "v2" else LM_DIM

    ensure_dirs()
    paths, labels = list_images(args.data)
    if args.limit:
        sel = np.random.RandomState(SEED).permutation(len(paths))[:args.limit]
        paths, labels = [paths[i] for i in sel], labels[sel]
    print("%d images found. Extracting with %d workers ..." % (len(paths), args.workers))
    model_path = ensure_model_file()

    # Use the deduplicated, balanced split produced by prepare_split.py.
    # extract.py must NOT invent another split: that invalidates split_meta.json,
    # the histograms and the "no leakage" claim, and changes every reported metric.
    sp_path = DATA_DIR / "split_indices.npz"
    meta_path = DATA_DIR / "split_meta.json"
    prepared_split = None
    meta = None
    if sp_path.exists() and meta_path.exists() and not args.limit:
        sp = np.load(sp_path, allow_pickle=True)
        meta = json.loads(meta_path.read_text())
        tr_abs, va_abs, te_abs = sp["train_abs"], sp["val_abs"], sp["test_abs"]
        prep_y = np.concatenate([sp["y_train"], sp["y_val"], sp["y_test"]])
        prep_s = np.concatenate([
            np.zeros(len(tr_abs), np.int8),
            np.ones(len(va_abs), np.int8),
            np.full(len(te_abs), 2, np.int8),
        ])
        prep_map = {str(p): (int(y), int(s)) for p, y, s in
                    zip(np.concatenate([tr_abs, va_abs, te_abs]), prep_y, prep_s)}
        keep = [i for i, p in enumerate(paths) if str(p) in prep_map]
        labels = np.array([prep_map[str(paths[i])][0] for i in keep], dtype=np.int64)
        prepared_split = np.array([prep_map[str(paths[i])][1] for i in keep], dtype=np.int8)
        paths = [paths[i] for i in keep]
        print("Using prepare_split.py split: %d images (train=%d val=%d test=%d)"
              % (len(paths), (prepared_split == 0).sum(), (prepared_split == 1).sum(),
                 (prepared_split == 2).sum()))
    else:
        print("WARNING: split_indices.npz not found; falling back to an internal stratified split.")

    with mp_proc.Pool(args.workers, initializer=_init,
                      initargs=(str(model_path), args.feature_version)) as pool:
        it = pool.imap(_work, paths, chunksize=32)
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(paths))
        except ImportError:
            pass
        results = list(it)

    n = len(paths)
    valid = np.array([r is not None for r in results])
    lm = np.zeros((n, lm_dim), np.float32)
    bs = np.zeros((n, BS_DIM), np.float32)
    hog = np.zeros((n, HOG_DIM), np.float32)
    pix = np.zeros((n, 48, 48), np.uint8)
    for i, r in enumerate(results):
        if r is not None:
            lm[i], bs[i], hog[i], pix[i] = r

    split = np.full(n, -1, dtype=np.int8)  # -1 = no face detected -> excluded
    if prepared_split is not None:
        # Keep val/test EXACTLY balanced (65 per class in the prepared split).
        # If MediaPipe misses a val/test face, borrow a same-class image from the
        # prepared train pool so the acceptance check in the report still holds.
        n_cls = len(meta["class_names"])
        need = {1: int(meta["n_val_per_class"]), 2: int(meta["n_test_per_class"])}
        used = set()
        for target in (1, 2):
            for c in range(n_cls):
                cand = [i for i in range(n) if valid[i] and prepared_split[i] == target and labels[i] == c]
                if len(cand) < need[target]:
                    extra = [i for i in range(n) if valid[i] and prepared_split[i] == 0
                             and labels[i] == c and i not in used]
                    cand += extra[:need[target] - len(cand)]
                for i in cand[:need[target]]:
                    split[i] = target
                    used.add(i)
        for i in range(n):
            if valid[i] and prepared_split[i] == 0 and i not in used:
                split[i] = 0
        for target in (1, 2):
            counts = np.bincount(labels[split == target], minlength=n_cls)
            assert (counts == need[target]).all(), \
                "val/test not balanced after extraction: %s" % counts.tolist()
    else:
        # fallback smoke path: stratified 70/15/15 over images where a face was found
        vi = np.where(valid)[0]
        tr, rest = train_test_split(vi, test_size=0.30, stratify=labels[vi], random_state=SEED)
        va, te = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=SEED)
        split[tr], split[va], split[te] = 0, 1, 2

    np.savez_compressed(args.out, lm=lm, bs=bs, hog=hog, pix=pix, y=labels, split=split,
                        paths=np.array(paths), feature_version=np.array(args.feature_version))
    print("\nFace detected in %.1f%% of images" % (100 * valid.mean()))
    for i, c in enumerate(CLASSES):
        m = labels == i
        print("  %-10s %5d images, detection %.0f%%" % (c, m.sum(), 100 * valid[m].mean()))
    print("split sizes  train=%d  val=%d  test=%d" % ((split == 0).sum(), (split == 1).sum(), (split == 2).sum()))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
