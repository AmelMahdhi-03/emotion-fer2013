"""Per-class report: precision / recall / F1 per emotion, how often each class is predicted vs how often it
really occurs (bias towards happy/neutral?), and the most frequent confusions.

    python evaluate.py                       # best model from train.py
    python evaluate.py --suffix _aug         # the model trained with --aug
    python evaluate.py --tag pruned50
"""
import argparse

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import CLASSES, MODELS_DIR, NumpyMLP, Preprocessor, load_features, model_npz_path, resolve_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--tag", default="mlp")
    args = ap.parse_args()

    fs, safe = resolve_run(args.set, args.suffix)
    feats, y, split = load_features()
    te = split == 2
    pre = Preprocessor.load(MODELS_DIR / ("%s_mlp_pre.pkl" % safe))
    net = NumpyMLP.load(model_npz_path(safe, args.tag))
    pred = net.predict(pre.transform({b: feats[b][te] for b in pre.blocks}))
    yt = y[te]

    print("model:", safe, args.tag, "| test images:", len(yt), "\n")
    print(classification_report(yt, pred, target_names=CLASSES, digits=3))
    true_share = np.bincount(yt, minlength=7) / len(yt)
    pred_share = np.bincount(pred, minlength=7) / len(pred)
    print("share of the test set vs share of predictions (a big gap = bias):")
    for i, c in enumerate(CLASSES):
        print("  %-10s true %5.1f%%   predicted %5.1f%%" % (c, 100 * true_share[i], 100 * pred_share[i]))
    cm = confusion_matrix(yt, pred, labels=list(range(7)))
    pairs = sorted([(cm[i, j], i, j) for i in range(7) for j in range(7) if i != j], reverse=True)[:8]
    print("\nmost frequent confusions:")
    for n, i, j in pairs:
        print("  %-10s -> %-10s %4d  (%.0f%% of all %s)" % (CLASSES[i], CLASSES[j], n, 100 * n / cm[i].sum(), CLASSES[i]))


if __name__ == "__main__":
    main()
