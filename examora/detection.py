"""
detection.py
============
Lightweight per-frame face detection, image-quality checks and head-pose
(yaw) estimation. Runs on every camera frame in the main thread, so it must
stay fast.

Detector
--------
* YuNet (OpenCV `FaceDetectorYN`, ONNX weights shared with DeepFace) is used
  when its weight file is available. It returns 5 facial landmarks (eyes, nose,
  mouth corners), which the head-turn challenge needs.
* If the YuNet weights are missing, the OpenCV Haar cascade is used instead.
  Haar gives no landmarks, so `landmarks_available` is False and the head-turn
  challenge reports UNAVAILABLE instead of guessing.

Yaw ratio
---------
`estimate_yaw_ratio` projects the nose tip onto the line through both eyes and
divides by the eye distance. About 0 means frontal; the magnitude grows as the
head turns. A flat photograph that is rotated keeps roughly the same ratio,
because the nose and eyes lie in the same plane, which is one reason the
challenge is harder to pass with a printed photo. Positive values mean the nose
moved towards the RIGHT of the raw (non-mirrored) camera image, i.e. towards
the student's LEFT.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Settings

Box = Tuple[int, int, int, int]  # x, y, w, h

ISSUE_MESSAGES = {
    "TOO_DARK": "IMAGE TOO DARK - IMPROVE LIGHTING",
    "TOO_BRIGHT": "IMAGE TOO BRIGHT - REDUCE GLARE",
    "BLURRY": "IMAGE BLURRY - HOLD STILL / CLEAN LENS",
    "FACE_TOO_SMALL": "FACE TOO SMALL - MOVE CLOSER",
    "FACE_AT_EDGE": "FACE NOT FULLY VISIBLE - CENTRE YOUR FACE",
    "INVALID_FRAME": "INVALID CAMERA FRAME",
}


@dataclass
class FaceObservation:
    box: Box
    score: float = 1.0
    landmarks: Optional[np.ndarray] = None  # 5x2: right eye, left eye, nose, mouth R, mouth L

    @property
    def yaw_ratio(self) -> Optional[float]:
        return estimate_yaw_ratio(self.landmarks)


@dataclass
class FrameAnalysis:
    faces: List[FaceObservation] = field(default_factory=list)
    valid: bool = True               # False for empty / malformed frames
    usable: bool = False             # exactly one face AND good enough image quality
    issue: Optional[str] = None      # why a single visible face is not usable

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def primary(self) -> Optional[FaceObservation]:
        return self.faces[0] if len(self.faces) == 1 else None

    @property
    def boxes(self) -> List[Box]:
        return [f.box for f in self.faces]


def is_valid_frame(frame) -> bool:
    return (isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3
            and frame.shape[0] >= 32 and frame.shape[1] >= 32)


def estimate_yaw_ratio(landmarks: Optional[np.ndarray]) -> Optional[float]:
    """Signed nose offset along the eye axis, in units of eye distance (see module doc)."""
    if landmarks is None or len(landmarks) < 3:
        return None
    right_eye, left_eye, nose = (np.asarray(landmarks[i], dtype=float) for i in range(3))
    axis = left_eye - right_eye           # points to image-right for an upright face
    eye_distance = float(np.hypot(*axis))
    if eye_distance < 1.0:
        return None
    unit = axis / eye_distance
    offset = nose - (right_eye + left_eye) / 2.0
    return float(np.dot(offset, unit) / eye_distance)


def remove_overlapping_boxes(boxes: List[Box]) -> List[Box]:
    """Haar detectors can report the same face twice; keep the larger box."""
    kept: List[Box] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        x, y, w, h = box
        duplicate = False
        for kx, ky, kw, kh in kept:
            ix = max(0, min(x + w, kx + kw) - max(x, kx))
            iy = max(0, min(y + h, ky + kh) - max(y, ky))
            if ix * iy > 0.5 * min(w * h, kw * kh):
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def check_face_quality(frame, box: Box, settings: Settings) -> Optional[str]:
    """Return an issue code if the single face is not good enough to verify."""
    x, y, w, h = box
    height, width = frame.shape[:2]
    if min(w, h) < settings.min_usable_face_pixels:
        return "FACE_TOO_SMALL"
    margin = 2
    if x <= margin or y <= margin or x + w >= width - margin or y + h >= height - margin:
        return "FACE_AT_EDGE"
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return "FACE_TOO_SMALL"
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < settings.min_brightness:
        return "TOO_DARK"
    if brightness > settings.max_brightness:
        return "TOO_BRIGHT"
    gray = cv2.resize(gray, (settings.quality_roi_size, settings.quality_roi_size))
    if cv2.Laplacian(gray, cv2.CV_64F).var() < settings.min_sharpness:
        return "BLURRY"
    return None


class FaceDetector:
    """Fast face detector with optional landmarks (YuNet) and a Haar fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.backend = "none"
        self.warning = ""
        self._yunet = None
        self._yunet_size: Tuple[int, int] = (0, 0)
        self._haar = None

        if settings.yunet_model.is_file() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(settings.yunet_model), "", (320, 320),
                    settings.detector_score_threshold, 0.3, 50)
                self.backend = "yunet"
            except cv2.error as exc:
                self.warning = f"YuNet could not be loaded ({exc}); using Haar cascade"
        else:
            self.warning = (f"YuNet weights not found at {settings.yunet_model}; using Haar "
                            "cascade (no landmarks, head-turn challenge unavailable). "
                            "Run `python -m examora.selfcheck` to download them.")

        if self._yunet is None:
            haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if haar.empty():
                raise RuntimeError("No face detector available: YuNet missing and Haar cascade "
                                   "could not be loaded.")
            self._haar = haar
            self.backend = "haar"

    @property
    def landmarks_available(self) -> bool:
        return self._yunet is not None

    # ------------------------------------------------------------------------
    def detect(self, frame) -> List[FaceObservation]:
        if self._yunet is not None:
            faces = self._detect_yunet(frame)
        else:
            faces = self._detect_haar(frame)
        # Largest face first, so `primary` and drawing are stable.
        return sorted(faces, key=lambda f: f.box[2] * f.box[3], reverse=True)

    def _detect_yunet(self, frame) -> List[FaceObservation]:
        height, width = frame.shape[:2]
        if self._yunet_size != (width, height):
            self._yunet.setInputSize((width, height))
            self._yunet_size = (width, height)
        _, raw = self._yunet.detect(frame)
        faces = []
        if raw is None:
            return faces
        for row in raw:
            x, y, w, h = (int(round(v)) for v in row[:4])
            x0, y0 = max(0, x), max(0, y)
            w, h = min(x + w, width) - x0, min(y + h, height) - y0
            if min(w, h) < self.settings.min_face_pixels:
                continue
            landmarks = np.asarray(row[4:14], dtype=float).reshape(5, 2)
            faces.append(FaceObservation((x0, y0, w, h), float(row[14]), landmarks))
        return faces

    def _detect_haar(self, frame) -> List[FaceObservation]:
        height, width = frame.shape[:2]
        scale = 480 / width if width > 480 else 1.0
        small = cv2.resize(frame, (int(width * scale), int(height * scale))) if scale < 1.0 else frame
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        min_size = max(24, int(self.settings.min_face_pixels * scale))
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                            minSize=(min_size, min_size))
        boxes = []
        for (x, y, w, h) in rects:
            x, y, w, h = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
            x, y = max(0, x), max(0, y)
            w, h = min(w, width - x), min(h, height - y)
            if w > 0 and h > 0:
                boxes.append((x, y, w, h))
        return [FaceObservation(b) for b in remove_overlapping_boxes(boxes)]

    # ------------------------------------------------------------------------
    def analyze(self, frame) -> FrameAnalysis:
        if not is_valid_frame(frame):
            return FrameAnalysis(valid=False, issue="INVALID_FRAME")
        analysis = FrameAnalysis(faces=self.detect(frame))
        if analysis.face_count == 1:
            analysis.issue = check_face_quality(frame, analysis.faces[0].box, self.settings)
            analysis.usable = analysis.issue is None
        return analysis
