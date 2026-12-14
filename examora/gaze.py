"""
gaze.py
=======
Eye tracking with MediaPipe Face Landmarker (the Face Mesh model: 478 points
including both irises, plus blendshapes such as eyeBlink / eyeLookDown).

Per frame (`GazeEstimator.analyse`) a few geometric features are measured:

  head_yaw    nose offset along the eye line / eye distance - the SAME yaw
              ratio as the head-turn challenge (detection.estimate_yaw_ratio),
              positive = towards the student's LEFT, times `yaw_sign`
  iris_h      iris position between the eye corners minus 0.5, averaged over
              both eyes; positive = eyes turned to the student's LEFT
  head_pitch  nose position between the eye line (0) and the mouth (1);
              grows when the head tilts down
  eye_v       blendshape eyeLookDown - eyeLookUp (both eyes); > 0 = looking down
  blink       blendshape eyeBlink (both eyes), 0 = open, 1 = closed

`classify_gaze` turns them into CENTER / LEFT / RIGHT / DOWN / UP / AWAY,
CLOSED (blink) or NO_FACE, RELATIVE to the student's own baseline measured in
the first seconds of monitoring (a laptop camera sits above the screen, an
external one may be off to the side). Gaze = head + eyes: a head turned left
with the eyes still on the screen cancels out and is not flagged.

`GazeTracker` (pure, tested with a fake clock) decides when looking away is
suspicious:
  * blinks and short glances never count: an incident opens only after the gaze
    has been off-screen CONTINUOUSLY for the configured time of its main
    direction (gaze_side_seconds, gaze_down_seconds, gaze_away_seconds, ...);
  * a blink or a look back shorter than gaze_return_tolerance_seconds does not
    reset the timer, so flicking back to the screen cannot hide a long look away;
  * eyes closed for longer than a blink (gaze_eyes_closed_seconds) count as DOWN;
  * one episode = one incident, closed with its total duration when the student
    looks back at the screen.

Nothing is saved: only the numbers above leave this module.
"""

from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import Settings
from .detection import estimate_yaw_ratio

CENTER, LEFT, RIGHT, DOWN, UP, AWAY = "CENTER", "LEFT", "RIGHT", "DOWN", "UP", "AWAY"
CLOSED, NO_FACE = "CLOSED", "NO_FACE"

# Face Mesh landmark indices (478-point model with irises)
_EYE_CORNERS = ((33, 133), (362, 263))
_IRIS_CENTRES = (468, 473)
_NOSE_TIP = 1
_MOUTH = (13, 14)


@dataclass
class GazeFeatures:
    face_found: bool
    head_yaw: float = 0.0
    iris_h: float = 0.0
    head_pitch: float = 0.0
    eye_v: float = 0.0
    blink: float = 0.0


@dataclass
class GazeBaseline:
    head_yaw: float
    iris_h: float
    head_pitch: float
    eye_v: float

    def describe(self) -> str:
        return (f"yaw={self.head_yaw:+.3f} iris={self.iris_h:+.3f} "
                f"pitch={self.head_pitch:.3f} eye_v={self.eye_v:+.3f}")


def features_from_landmarks(points: np.ndarray, blendshapes: Dict[str, float],
                            yaw_sign: float = 1.0) -> Optional[GazeFeatures]:
    """points: (N, 2) pixel coordinates of one face (N >= 478)."""
    if points is None or len(points) < 478:
        return None
    eyes = []
    for a, b in _EYE_CORNERS:
        p, q = points[a], points[b]
        left, right = (p, q) if p[0] <= q[0] else (q, p)   # image-left corner first
        eyes.append((left, right, (left + right) / 2.0))
    eyes.sort(key=lambda e: e[2][0])                       # image-left eye first

    iris_offsets = []
    for index in _IRIS_CENTRES:
        iris = points[index]
        left, right, centre = min(eyes, key=lambda e: float(np.hypot(*(e[2] - iris))))
        axis = right - left
        length2 = float(np.dot(axis, axis))
        if length2 < 1.0:
            return None
        iris_offsets.append(float(np.dot(iris - left, axis) / length2) - 0.5)

    nose = points[_NOSE_TIP]
    # [image-left eye, image-right eye, nose] = YuNet order (student's right eye first)
    yaw = estimate_yaw_ratio(np.array([eyes[0][2], eyes[1][2], nose]))
    if yaw is None:
        return None
    eye_mid = (eyes[0][2] + eyes[1][2]) / 2.0
    mouth = (points[_MOUTH[0]] + points[_MOUTH[1]]) / 2.0
    vertical = mouth - eye_mid
    length = float(np.hypot(*vertical))
    if length < 1.0:
        return None
    pitch = float(np.dot(nose - eye_mid, vertical / length) / length)

    def both(name: str) -> float:
        return (blendshapes.get(name + "Left", 0.0) + blendshapes.get(name + "Right", 0.0)) / 2.0

    return GazeFeatures(True, head_yaw=yaw * yaw_sign,
                        iris_h=float(np.mean(iris_offsets)) * yaw_sign,
                        head_pitch=pitch, eye_v=both("eyeLookDown") - both("eyeLookUp"),
                        blink=both("eyeBlink"))


def classify_gaze(f: GazeFeatures, base: GazeBaseline, s: Settings) -> str:
    if not f.face_found:
        return NO_FACE
    if f.blink >= s.gaze_blink_threshold:
        return CLOSED
    yaw = f.head_yaw - base.head_yaw
    if abs(yaw) >= s.gaze_away_yaw:
        return AWAY
    h = yaw / s.gaze_head_yaw_limit + (f.iris_h - base.iris_h) / s.gaze_iris_limit
    v = ((f.head_pitch - base.head_pitch) / s.gaze_head_pitch_limit
         + (f.eye_v - base.eye_v) / s.gaze_eye_vertical_limit)
    if abs(h) >= 1.0 and abs(h) >= abs(v):
        return LEFT if h > 0 else RIGHT
    if abs(v) >= 1.0:
        return DOWN if v > 0 else UP
    return CENTER



class GazeEstimator:
    MODEL_DESCRIPTION = "MediaPipe Face Landmarker (478 landmarks incl. iris, blendshapes)"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.available = False
        self.state = "NOT_LOADED"
        self.error = ""
        self._landmarker = None
        self._mp = None
        self._last_ms = -1

    def load(self) -> bool:
        path = self.settings.gaze_model
        if not path.is_file():
            self.state, self.error = "FAILED", (f"Face Landmarker model not found at {path}; "
                                                "run `python -m examora.fetch_models`")
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=2,                     # pick the largest; extra faces are another module's job
                output_face_blendshapes=True)
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
        except ImportError as exc:
            self.state, self.error = "FAILED", (f"mediapipe is not installed ({exc}); see "
                                                "README.md, Behaviour monitoring")
            return False
        except Exception as exc:
            self.state, self.error = "FAILED", f"Face Landmarker could not be loaded: {exc}"
            return False
        self.available, self.state = True, "READY"
        return True

    def analyse(self, image, timestamp: float) -> GazeFeatures:
        """Features of the largest face in a BGR frame (`timestamp` = time.monotonic())."""
        if not self.available:
            return GazeFeatures(False)
        stamp_ms = max(int(timestamp * 1000), self._last_ms + 1)   # VIDEO mode: strictly increasing
        self._last_ms = stamp_ms
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), stamp_ms)
        if not result.face_landmarks:
            return GazeFeatures(False)
        height, width = image.shape[:2]
        faces = [np.array([(p.x * width, p.y * height) for p in face], dtype=float)
                 for face in result.face_landmarks]
        areas = [float(np.ptp(f[:, 0]) * np.ptp(f[:, 1])) for f in faces]
        best = int(np.argmax(areas))
        shapes = {}
        if result.face_blendshapes and best < len(result.face_blendshapes):
            shapes = {c.category_name: float(c.score) for c in result.face_blendshapes[best]}
        features = features_from_landmarks(faces[best], shapes, self.settings.yaw_sign)
        return features if features is not None else GazeFeatures(False)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class GazeCalibrator:
    """Median of open-eyed, roughly frontal samples over `gaze_calibration_seconds`."""

    MIN_SAMPLES = 10

    def __init__(self, settings: Settings):
        self.settings = settings
        self.samples: List[GazeFeatures] = []
        self.started: Optional[float] = None

    def add(self, now: float, f: GazeFeatures) -> Optional[GazeBaseline]:
        s = self.settings
        if (not f.face_found or f.blink >= s.gaze_blink_threshold
                or abs(f.head_yaw) > s.gaze_calibration_max_yaw):
            return None
        if self.started is None:
            self.started = now
        self.samples.append(f)
        if (now - self.started < s.gaze_calibration_seconds
                or len(self.samples) < self.MIN_SAMPLES):
            return None
        return GazeBaseline(median(x.head_yaw for x in self.samples),
                            median(x.iris_h for x in self.samples),
                            median(x.head_pitch for x in self.samples),
                            median(x.eye_v for x in self.samples))


class GazeTracker:
    """Duration logic for off-screen episodes (see module doc)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.thresholds = {LEFT: settings.gaze_side_seconds, RIGHT: settings.gaze_side_seconds,
                           DOWN: settings.gaze_down_seconds, UP: settings.gaze_up_seconds,
                           AWAY: settings.gaze_away_seconds}
        self.reset()

    def reset(self) -> None:
        self.start: Optional[float] = None
        self.last_off: Optional[float] = None
        self.last_sample: Optional[float] = None
        self.closed_since: Optional[float] = None
        self.time_by_direction: Dict[str, float] = defaultdict(float)
        self.incident_open = False
        self.last_duration = 0.0
        self.last_direction = ""

    @property
    def active(self) -> bool:
        return self.start is not None

    @property
    def direction(self) -> str:
        """Main direction of the current (or last) episode."""
        if self.time_by_direction:
            return max(self.time_by_direction, key=self.time_by_direction.get)
        return self.last_direction

    def elapsed(self, now: float) -> float:
        return 0.0 if self.start is None else now - self.start

    def breakdown(self) -> str:
        return ", ".join(f"{d} {t:.1f}s" for d, t in
                         sorted(self.time_by_direction.items(), key=lambda kv: -kv[1]))

    def update(self, now: float, direction: str) -> Optional[str]:
        dt = 0.0 if self.last_sample is None else min(now - self.last_sample, 0.5)
        self.last_sample = now

        if direction == CLOSED:            # blink: neutral, unless the eyes stay closed
            if self.closed_since is None:
                self.closed_since = now
            if now - self.closed_since >= self.settings.gaze_eyes_closed_seconds:
                direction = DOWN
        else:
            self.closed_since = None

        if direction in self.settings.gaze_flagged_directions:
            if self.start is None:
                self.start = now
                self.time_by_direction.clear()
            self.time_by_direction[direction] += dt
            self.last_off = now
            if not self.incident_open and now - self.start >= self.thresholds[self.direction]:
                self.incident_open = True
                return "opened"
            return None

        if direction == CLOSED:            # a blink inside an episode neither counts nor ends it
            return None
        if self.start is not None and now - self.last_off >= self.settings.gaze_return_tolerance_seconds:
            was_open = self.incident_open
            self.last_duration = self.last_off - self.start
            self.last_direction = self.direction
            self.start = None
            self.incident_open = False
            if not was_open:
                self.time_by_direction.clear()
            return "closed" if was_open else None
        return None
