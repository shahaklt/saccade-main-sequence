# MediaPipe FaceLandmarker wrapper: BGR frame -> gaze angle (degrees) + blink + iris pixels.

import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

# FaceMesh indices. iris centers: 468 (right eye), 473 (left eye).
RIGHT_EYE = {"iris": 468, "outer": 33, "inner": 133, "top": 159, "bottom": 145}
LEFT_EYE = {"iris": 473, "outer": 263, "inner": 362, "top": 386, "bottom": 374}

# Rough eyeball-rotation gain. A normalized iris offset of 1.0 eye-width maps to about
# this many degrees of gaze rotation. The main-sequence SHAPE (peak velocity rising and
# saturating with amplitude) holds regardless of the exact gain; this just sets the axis
# units. See README "Caveats".
DEG_PER_U_H = 45.0
DEG_PER_U_V = 38.0


def ensure_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def eye_offset(lm, e):
    cx = (lm[e["outer"], 0] + lm[e["inner"], 0]) / 2
    cy = (lm[e["top"], 1] + lm[e["bottom"], 1]) / 2
    w = abs(lm[e["outer"], 0] - lm[e["inner"], 0]) + 1e-6
    h = abs(lm[e["bottom"], 1] - lm[e["top"], 1]) + 1e-6
    return (lm[e["iris"], 0] - cx) / w, (lm[e["iris"], 1] - cy) / h


def gaze_angle(lm):
    ul, vl = eye_offset(lm, LEFT_EYE)
    ur, vr = eye_offset(lm, RIGHT_EYE)
    u = (ul + ur) / 2.0
    v = (vl + vr) / 2.0
    return u * DEG_PER_U_H, v * DEG_PER_U_V


def ear(lm, e):
    h = abs(lm[e["bottom"], 1] - lm[e["top"], 1])
    w = abs(lm[e["outer"], 0] - lm[e["inner"], 0]) + 1e-6
    return h / w


class GazeTracker:
    def __init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(image)
        if not res.face_landmarks:
            return None
        lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
        ax, ay = gaze_angle(lm)
        blink = self._blink(res, lm)
        h, w = frame_bgr.shape[:2]
        iris = {
            "left": (int(lm[LEFT_EYE["iris"], 0] * w), int(lm[LEFT_EYE["iris"], 1] * h)),
            "right": (int(lm[RIGHT_EYE["iris"], 0] * w), int(lm[RIGHT_EYE["iris"], 1] * h)),
        }
        return {"angle": (ax, ay), "blink": blink, "iris": iris}

    def _blink(self, res, lm):
        if res.face_blendshapes:
            scores = {c.category_name: c.score for c in res.face_blendshapes[0]}
            bl = scores.get("eyeBlinkLeft", 0.0)
            br = scores.get("eyeBlinkRight", 0.0)
            return float(max(bl, br))
        e = (ear(lm, LEFT_EYE) + ear(lm, RIGHT_EYE)) / 2
        return float(np.clip(1.0 - e * 3.0, 0.0, 1.0))
