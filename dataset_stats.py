"""Histograms of the dataset (for the report). Reads data/features.npz, writes png files in results/.

    python dataset_stats.py
  hist_classes.png    number of photos per emotion (train / val / test / no face detected)
  hist_intensity.png  pixel-intensity histogram (all photos) + histogram of the mean brightness of each photo, per class
  mean_faces.png      average face of each emotion
"""
import numpy as np

from common import CLASSES, DATA_DIR, RESULTS_DIR, ensure_dirs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dirs()
    d = np.load(DATA_DIR / "features.npz")
    pix, y, split = d["pix"], d["y"], d["split"]
    n_cls = len(CLASSES)

    # 1) photos per class -------------------------------------------------------------------------------------
    groups = [("train", split == 0), ("validation", split == 1), ("test", split == 2), ("no face detected", split == -1)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = np.zeros(n_cls)
    for name, mask in groups:
        c = np.bincount(y[mask], minlength=n_cls)
        ax.bar(CLASSES, c, bottom=bottom, label=name)
        bottom += c
    for i, t in enumerate(bottom):
        ax.text(i, t + 0.01 * bottom.max(), str(int(t)), ha="center", fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.set_ylabel("number of photos")
    ax.set_title("Dataset histogram: photos per emotion (total %d)" % len(y))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hist_classes.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("class counts:", dict(zip(CLASSES, np.bincount(y, minlength=n_cls).tolist())))

    # 2) intensity histograms (only photos where a face was found: the others are stored as zeros) -------------
    ok = split >= 0
    p, yy = pix[ok], y[ok]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    hist = np.bincount(p.reshape(-1), minlength=256)
    ax[0].bar(np.arange(256), hist / hist.sum(), width=1.0)
    ax[0].set_title("Pixel intensity histogram (all %d photos)" % len(p))
    ax[0].set_xlabel("gray level (0 = black, 255 = white)")
    ax[0].set_ylabel("fraction of pixels")
    brightness = p.reshape(len(p), -1).mean(1)
    bins = np.linspace(0, 255, 41)
    for i, c in enumerate(CLASSES):
        ax[1].hist(brightness[yy == i], bins=bins, histtype="step", density=True, linewidth=1.6, label=c)
    ax[1].set_title("Mean brightness of each photo, per emotion")
    ax[1].set_xlabel("mean gray level of the photo")
    ax[1].set_ylabel("density")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hist_intensity.png", dpi=130)
    plt.close(fig)

    # 3) mean face per class --------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, n_cls, figsize=(2.0 * n_cls, 2.5))
    for i, c in enumerate(CLASSES):
        ax[i].imshow(p[yy == i].mean(0), cmap="gray")
        ax[i].set_title(c, fontsize=9)
        ax[i].axis("off")
    fig.suptitle("Average face per emotion")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mean_faces.png", dpi=130)
    plt.close(fig)
    print("saved hist_classes.png, hist_intensity.png, mean_faces.png in", RESULTS_DIR)


if __name__ == "__main__":
    main()
