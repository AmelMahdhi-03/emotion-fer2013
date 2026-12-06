"""Build synthetic feature tables for --quick smoke tests (no real faces / MediaPipe needed).

    python prepare_split.py --quick
    python build_quick_features.py
    python train.py --quick --models mlp,cnn --epochs 3 --cnn-epochs 3
"""
import json
from pathlib import Path

import numpy as np

from common import CLASSES, DATA_DIR, SEED, ensure_dirs
from features import LM_DIM, BS_DIM, HOG_DIM


def main():
    ensure_dirs()
    meta_path = DATA_DIR / "split_meta.json"
    split_path = DATA_DIR / "split_indices.npz"
    if not meta_path.exists() or not split_path.exists():
        raise SystemExit("Run prepare_split.py --quick first.")

    meta = json.loads(meta_path.read_text())
    d = np.load(split_path, allow_pickle=True)
    y_tr, y_va, y_te = d["y_train"], d["y_val"], d["y_test"]
    class_names = meta["class_names"]
    n_cls = len(class_names)
    rng = np.random.RandomState(SEED)

    def synth_block(y, dim, scale=1.0):
        # class-conditional Gaussian + noise so a shallow MLP can learn something
        X = rng.randn(len(y), dim).astype(np.float32) * 0.5
        for c in range(n_cls):
            m = y == c
            if m.any():
                X[m] += scale * (c + 1) * 0.15
        return X

    def synth_pix(y, size=48):
        pix = rng.randint(40, 180, (len(y), size, size), dtype=np.uint8)
        for c in range(n_cls):
            m = y == c
            if m.any():
                pix[m, 10:20, 10:20] = min(255, 80 + 20 * c)
        return pix

    # concatenate splits in order train / val / test
    y = np.concatenate([y_tr, y_va, y_te])
    split = np.concatenate([
        np.zeros(len(y_tr), np.int8),
        np.ones(len(y_va), np.int8),
        np.full(len(y_te), 2, np.int8),
    ])
    lm = synth_block(y, LM_DIM, 1.0)
    bs = synth_block(y, BS_DIM, 0.8)
    hog = synth_block(y, HOG_DIM, 0.6)
    pix = synth_pix(y, 48)

    # paths placeholder
    paths = np.array(
        ["train/%d" % i for i in range(len(y_tr))] +
        ["val/%d" % i for i in range(len(y_va))] +
        ["test/%d" % i for i in range(len(y_te))]
    )

    out = DATA_DIR / "features.npz"
    np.savez_compressed(out, lm=lm, bs=bs, hog=hog, pix=pix, y=y, split=split, paths=paths)
    print("saved", out, "shapes lm=%s pix=%s" % (lm.shape, pix.shape))
    print("split train/val/test = %d/%d/%d" % ((split == 0).sum(), (split == 1).sum(), (split == 2).sum()))
    print("class counts train:", dict(zip(class_names, np.bincount(y[split == 0], minlength=n_cls).tolist())))


if __name__ == "__main__":
    main()
