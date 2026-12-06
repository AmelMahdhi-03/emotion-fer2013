"""Webcam demo (base): MediaPipe landmarks + small numpy MLP. Run: python webcam.py"""
import argparse
import os
import time

import cv2
import numpy as np

from common import CLASSES, MODELS_DIR, NumpyMLP, Preprocessor, Smoother, model_npz_path, resolve_run
from features import FeatureExtractor

COLORS = [(0, 0, 255), (0, 128, 0), (255, 0, 255), (0, 220, 255), (200, 200, 200), (255, 128, 0), (0, 165, 255)]


def resolve_model(args):
    """Select model. --model takes a base name (e.g. best_depth_mlp, best_v2_mlp).
    Default fallback: best_depth_mlp if present, else best_mlp.json selection."""
    if args.model:
        base = args.model
        npz = MODELS_DIR / (base + ".npz")
        pkl = MODELS_DIR / (base + "_pre.pkl")
        if not npz.exists() or not pkl.exists():
            raise SystemExit("Model not found: %s / %s" % (npz, pkl))
        return npz, pkl, base
    # default fallback: best_depth_mlp
    npz = MODELS_DIR / "best_depth_mlp.npz"
    pkl = MODELS_DIR / "best_depth_mlp_pre.pkl"
    if npz.exists() and pkl.exists():
        return npz, pkl, "best_depth_mlp"
    fs, safe = resolve_run(args.set, args.suffix)
    return model_npz_path(safe, args.tag), MODELS_DIR / ("%s_mlp_pre.pkl" % safe), safe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model base name in models/ (e.g. best_depth_mlp, best_v2_mlp)")
    ap.add_argument("--set", default=None)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--tag", default="mlp")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["dshow", "default"],
                    default="dshow" if os.name == "nt" else "default")
    ap.add_argument("--tau", type=float, default=0.35, help="smoothing time constant in seconds (0 = off)")
    ap.add_argument("--margin", type=float, default=0.08, help="hysteresis before label changes")
    ap.add_argument("--min-conf", type=float, default=0.0, help="below this show 'incertain' (0 = always show label)")
    args = ap.parse_args()

    npz_path, pre_path, name = resolve_model(args)
    pre = Preprocessor.load(pre_path)
    net = NumpyMLP.load(npz_path)
    need_hog = "hog" in pre.blocks
    feature_version = getattr(pre, "feature_version", "v1")
    print("model: %s | blocks: %s" % (npz_path.name, "+".join(pre.blocks)))

    ex = FeatureExtractor(min_conf=0.5, want_blendshapes="bs" in pre.blocks,
                          feature_version=feature_version)
    sm = Smoother(tau=args.tau, margin=args.margin)
    if args.backend == "dshow":
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera %d (try --camera 1 or --backend default)." % args.camera)
    print("Camera open. Press q to quit.")

    fps, t_prev = 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            f = ex.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), want_hog=need_hog)
            if f is not None:
                k, prob = sm.update(net.predict_proba(pre.transform(f))[0], now)
                x0, y0, x1, y1 = f["bbox"]
                label = "incertain" if float(prob[k]) < args.min_conf else CLASSES[k]
                color = (180, 180, 180) if label == "incertain" else COLORS[k]
                cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                cv2.putText(frame, label, (x0, max(20, y0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                for i, c in enumerate(CLASSES):
                    xbar, ybar = 10, 45 + 22 * i
                    w = int(140 * float(prob[i]))
                    cv2.rectangle(frame, (xbar, ybar), (xbar + w, ybar + 14), COLORS[i], -1)
                    cv2.rectangle(frame, (xbar, ybar), (xbar + 140, ybar + 14), (80, 80, 80), 1)
                    cv2.putText(frame, c, (xbar + 150, ybar + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            dt = max(now - t_prev, 1e-6)
            fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            t_prev = now
            cv2.putText(frame, "%.0f FPS" % fps, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Emotions (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
