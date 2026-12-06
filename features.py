"""Image -> compact feature vectors, with MediaPipe Face Landmarker.

Three feature blocks (all computed from ONE MediaPipe call, so they cost almost nothing extra):
  lm  : normalised key landmarks (x,y) + a few geometric ratios (mouth opening, eye opening, ...)
  bs  : 52 MediaPipe blendshape scores (smile, jawOpen, browDown, ...)
  hog : Histogram of Oriented Gradients on a 48x48 face crop (cropped from the landmarks bbox)
"""
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from common import MODELS_DIR

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = MODELS_DIR / "face_landmarker.task"

LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
        185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
L_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
R_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
NOSE = [1, 2, 4, 5, 6, 19, 94, 168, 195, 197]
KEY_IDX = sorted(set(LIPS + L_EYE + R_EYE + L_BROW + R_BROW + OVAL + NOSE))

N_GEO = 10
LM_DIM = 2 * len(KEY_IDX) + N_GEO
NOSE_V2 = NOSE + [98, 327, 129, 358]
KEY_IDX_V2 = sorted(set(LIPS + L_EYE + R_EYE + L_BROW + R_BROW + OVAL + NOSE_V2))
N_GEO_V2 = 22
LM_DIM_V2 = 2 * len(KEY_IDX_V2) + N_GEO_V2
BS_DIM = 52
HOG_SIZE = 48
_HOG = cv2.HOGDescriptor((HOG_SIZE, HOG_SIZE), (16, 16), (8, 8), (8, 8), 9)
HOG_DIM = int(_HOG.getDescriptorSize())  # 900


def ensure_model_file(path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading face_landmarker.task (~4 MB) ...")
        try:
            urllib.request.urlretrieve(MODEL_URL, str(path))
        except Exception as e:  # noqa
            raise SystemExit("Download failed (%s).\nDownload it manually from:\n  %s\nand save it as:\n  %s"
                             % (e, MODEL_URL, path))
    return path


def normalize_points(pts):
    """pts: (468,2) in pixels -> centred, rotated so the eyes are horizontal,
    scaled by the inter-ocular distance (stable even when the mouth opens)."""
    pts = pts - pts.mean(0)
    v = pts[263] - pts[33]
    ang = np.arctan2(v[1], v[0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = pts @ R.T
    return pts / (np.linalg.norm(v) + 1e-8)


def _d(p, a, b):
    return float(np.linalg.norm(p[a] - p[b]))


def geo_features(p):
    """10 hand-made ratios on normalised points (smile, mouth open, eye open, brow raise, frown)."""
    return np.array([
        _d(p, 61, 291),                        # mouth width
        _d(p, 13, 14),                         # inner lip opening
        _d(p, 0, 17),                          # outer lip opening
        _d(p, 386, 374),                       # left eye opening
        _d(p, 159, 145),                       # right eye opening
        _d(p, 105, 159),                       # right brow -> eye
        _d(p, 334, 386),                       # left brow -> eye
        (p[61, 1] + p[291, 1]) / 2 - p[13, 1],  # mouth corners vs centre (smile / frown)
        _d(p, 107, 336),                       # inner brows distance (frown)
        _d(p, 10, 152),                        # face height / eye distance
    ], dtype=np.float32)


def _angle(p, a, b):
    delta = p[b] - p[a]
    return float(np.arctan2(delta[1], delta[0]) / np.pi)


def geo_features_v2(p):
    """22 distances and orientations from normalized brow, nose, eye, and mouth landmarks."""
    return np.array([
        _d(p, 61, 291),
        _d(p, 13, 14),
        _d(p, 0, 17),
        _d(p, 386, 374),
        _d(p, 159, 145),
        _d(p, 105, 159),
        _d(p, 334, 386),
        _d(p, 107, 336),
        _d(p, 168, 6),
        _d(p, 98, 327),
        _d(p, 1, 13),
        _angle(p, 276, 300),
        _angle(p, 46, 70),
        _angle(p, 168, 6),
        _angle(p, 98, 327),
        _angle(p, 61, 291),
        _angle(p, 0, 13),
        _angle(p, 17, 14),
        _angle(p, 263, 362),
        _angle(p, 33, 133),
        _angle(p, 105, 159),
        _angle(p, 334, 386),
    ], dtype=np.float32)


def face_crop(gray, pts_px, margin=0.15, size=HOG_SIZE):
    H, W = gray.shape[:2]
    x0, y0 = pts_px.min(0)
    x1, y1 = pts_px.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0, int(x0 - margin * w)), min(W, int(x1 + margin * w))
    y0, y1 = max(0, int(y0 - margin * h)), min(H, int(y1 + margin * h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, (x0, y0, x1, y1)
    return cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA), (x0, y0, x1, y1)


class FeatureExtractor:
    def __init__(self, model_path=None, min_conf=0.5, want_blendshapes=True, feature_version="v1"):
        if feature_version not in ("v1", "v2"):
            raise ValueError("feature_version must be 'v1' or 'v2'")
        model_path = ensure_model_file() if model_path is None else model_path
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=min_conf, min_face_presence_confidence=min_conf,
            output_face_blendshapes=want_blendshapes)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.want_blendshapes = want_blendshapes
        self.feature_version = feature_version
        self.warned_bs = False

    def extract(self, rgb, want_hog=True):
        """rgb: HxWx3 uint8. Returns dict(lm, bs, hog, bbox) or None if no face."""
        rgb = np.ascontiguousarray(rgb)
        H, W = rgb.shape[:2]
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        pts = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0][:468]], dtype=np.float32)
        npts = normalize_points(pts)
        if self.feature_version == "v2":
            lm = np.concatenate([npts[KEY_IDX_V2].reshape(-1), geo_features_v2(npts)]).astype(np.float32)
        else:
            lm = np.concatenate([npts[KEY_IDX].reshape(-1), geo_features(npts)]).astype(np.float32)

        if res.face_blendshapes and len(res.face_blendshapes[0]) == BS_DIM:
            bs = np.array([c.score for c in res.face_blendshapes[0]], dtype=np.float32)
        else:
            bs = np.zeros(BS_DIM, dtype=np.float32)
            if self.want_blendshapes and not self.warned_bs:
                print("WARNING: model returned no blendshapes -> 'bs' block will be zeros.")
                self.warned_bs = True

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        crop, bbox = face_crop(gray, pts)
        if want_hog:
            hog = _HOG.compute(crop).ravel().astype(np.float32) if crop is not None \
                else np.zeros(HOG_DIM, dtype=np.float32)
        else:
            hog = np.zeros(HOG_DIM, dtype=np.float32)
        return dict(lm=lm, bs=bs, hog=hog, bbox=bbox)

    def extract_dataset_image(self, gray):
        """Small dataset images (FER is 48x48): upscale to 192 and pad, otherwise MediaPipe misses the face."""
        interp = cv2.INTER_CUBIC if max(gray.shape[:2]) < 192 else cv2.INTER_AREA
        g = cv2.resize(gray, (192, 192), interpolation=interp)
        g = cv2.copyMakeBorder(g, 48, 48, 48, 48, cv2.BORDER_REPLICATE)
        return self.extract(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
