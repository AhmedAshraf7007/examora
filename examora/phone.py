"""
phone.py
========
Mobile phone detection with a YOLO object detector (YOLO11 exported to ONNX,
run with the onnxruntime that DeepFace already uses, so no PyTorch is needed).

Detector (`PhoneDetector`, `decode_yolo`)
----------------------------------------
* Looks for COCO class 67 ("cell phone"). The model input matches the webcam
  shape (480x640 for a 640x480 camera), so no compute is wasted on padding.
* False-positive filters, chosen from a measurement on COCO val2017 (README):
    - confidence >= phone_track_threshold (events START only at the higher
      phone_confidence_threshold, see the tracker);
    - look-alike rejection: dropped when the same box scores higher for a
      remote, mouse, keyboard, book or laptop;
    - boxes smaller than phone_min_box_fraction of the frame are ignored.
* Runs on CPU by default; `phone_execution_provider` selects CUDA / DirectML.
* It never stores or writes an image: only boxes and scores leave this module.

Tracker (`PhoneTracker`, pure, tested with a fake clock)
--------------------------------------------------------
    IDLE --K of last N strong hits, close together--> ACTIVE   "opened"  (one warning)
    ACTIVE --no phone for phone_clear_seconds------> COOLDOWN  "hidden"  (banner off)
    COOLDOWN --confirmed again---------------------> ACTIVE    "resumed" (same event,
                                                                          no new warning)
    COOLDOWN --no phone for phone_cooldown_seconds-> IDLE      "closed"  (total duration)

Get the model:  python -m examora.fetch_models   (see README.md)
"""

import ast
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import PHONE_PROVIDERS, Settings
from .detection import Box


@dataclass
class PhoneDetection:
    box: Box                 # x, y, w, h in the raw (non-mirrored) frame
    confidence: float
    lookalike: float = 0.0   # best look-alike class score on the same box


def decode_yolo(output: np.ndarray, scale: float, pad_x: int, pad_y: int,
                frame_shape: Tuple[int, int], settings: Settings,
                class_id: Optional[int] = None) -> List[PhoneDetection]:
    """YOLO (4 + classes, N) output -> filtered detections, highest confidence first."""
    s = settings
    class_id = s.phone_class_id if class_id is None else class_id
    scores = output[4 + class_id]
    keep = np.flatnonzero(scores >= s.phone_track_threshold)
    if keep.size == 0:
        return []
    lookalike = np.zeros(keep.size, np.float32)
    others = [c for c in s.phone_lookalike_classes if c != class_id]
    if others:
        lookalike = output[[4 + c for c in others]][:, keep].max(axis=0)
        mask = scores[keep] > lookalike
        keep, lookalike = keep[mask], lookalike[mask]
        if keep.size == 0:
            return []
    cx, cy, w, h = output[:4, keep]
    boxes = np.stack([(cx - w / 2 - pad_x) / scale, (cy - h / 2 - pad_y) / scale,
                      w / scale, h / scale], axis=1)
    kept_scores = scores[keep]
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), kept_scores.tolist(),
                               s.phone_track_threshold, s.phone_nms_threshold)
    height, width = frame_shape[:2]
    min_area = s.phone_min_box_fraction * width * height
    detections = []
    for i in np.array(indices).reshape(-1):
        bx, by, bw, bh = boxes[i]
        x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
        x1, y1 = min(width, int(round(bx + bw))), min(height, int(round(by + bh)))
        if (x1 - x0) * (y1 - y0) >= min_area:
            detections.append(PhoneDetection((x0, y0, x1 - x0, y1 - y0),
                                             float(kept_scores[i]), float(lookalike[i])))
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


class PhoneDetector:
    MODEL_DESCRIPTION = "YOLO11 (COCO) via onnxruntime"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.available = False
        self.state = "NOT_LOADED"
        self.error = ""
        self.class_name = ""
        self.provider = ""
        self._session = None
        self._input_name = ""
        self._input_hw = (640, 640)

    def load(self) -> bool:
        path = self.settings.phone_model
        if not path.is_file():
            self.state, self.error = "FAILED", (f"YOLO model not found at {path}; run "
                                                "`python -m examora.fetch_models`")
            return False
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.settings.phone_inference_threads
            options.inter_op_num_threads = 1
            installed = set(ort.get_available_providers())
            providers = [p for p in PHONE_PROVIDERS[self.settings.phone_execution_provider]
                         if p in installed] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(path), options, providers=providers)
            self.provider = self._session.get_providers()[0]
            model_input = self._session.get_inputs()[0]
            self._input_name = model_input.name
            height, width = model_input.shape[2], model_input.shape[3]
            if isinstance(height, int) and isinstance(width, int):
                self._input_hw = (height, width)
            names = self._session.get_modelmeta().custom_metadata_map.get("names")
            if names:
                self.class_name = ast.literal_eval(names).get(self.settings.phone_class_id, "")
        except Exception as exc:
            self.state, self.error = "FAILED", f"YOLO model could not be loaded: {exc}"
            return False
        self.available, self.state = True, "READY"
        self.MODEL_DESCRIPTION = (f"{path.stem} {self._input_hw[1]}x{self._input_hw[0]} "
                                  f"via onnxruntime {self.provider}")
        return True

    def close(self) -> None:
        self._session = None
        self.available, self.state = False, "CLOSED"

    # ------------------------------------------------------------------------
    def _letterbox(self, frame) -> Tuple[np.ndarray, float, int, int]:
        """Resize keeping the aspect ratio and pad to the model input (as YOLO was trained)."""
        in_h, in_w = self._input_hw
        height, width = frame.shape[:2]
        scale = min(in_w / width, in_h / height)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        pad_x, pad_y = (in_w - new_w) // 2, (in_h - new_h) // 2
        resized = frame if (new_w, new_h) == (width, height) else cv2.resize(
            frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (in_w, in_h):
            resized = cv2.copyMakeBorder(resized, pad_y, in_h - new_h - pad_y, pad_x,
                                         in_w - new_w - pad_x, cv2.BORDER_CONSTANT,
                                         value=(114, 114, 114))
        # One native call (BGR->RGB, HWC->NCHW, /255): keeps the GIL free for the preview.
        blob = cv2.dnn.blobFromImage(resized, 1.0 / 255.0, swapRB=True)
        return blob, scale, pad_x, pad_y

    def forward(self, frame) -> Tuple[np.ndarray, float, int, int]:
        """Raw model output (4 + classes, N) plus the letterbox parameters."""
        blob, scale, pad_x, pad_y = self._letterbox(frame)
        return self._session.run(None, {self._input_name: blob})[0][0], scale, pad_x, pad_y

    def detect(self, frame, class_id: Optional[int] = None) -> List[PhoneDetection]:
        if not self.available:
            return []
        output, scale, pad_x, pad_y = self.forward(frame)
        return decode_yolo(output, scale, pad_x, pad_y, frame.shape, self.settings, class_id)

    def analyse(self, image, timestamp: float) -> List[PhoneDetection]:
        """Entry point used by the background thread (see behaviour.py)."""
        return self.detect(image)


IDLE, ACTIVE, COOLDOWN = "IDLE", "ACTIVE", "COOLDOWN"


def _far_apart(a: Box, b: Box, max_jump: float) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    distance = float(np.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2)))
    return distance > max_jump * max(aw, ah, bw, bh)


class PhoneTracker:
    """Multi-frame confirmation, hysteresis and cooldown (see module doc)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.state = IDLE
        self.history: deque = deque(maxlen=self.settings.phone_confirm_window)  # (time, box)|None
        self._new_event()

    def _new_event(self) -> None:
        self.first_seen: Optional[float] = None
        self.last_seen: Optional[float] = None
        self.peak_confidence = 0.0
        self.confidence_sum = 0.0
        self.frames_seen = 0
        self.last_box: Optional[Box] = None
        self.confirmed_hits = 0
        self.reappearances = 0

    # ---- properties used for logging and the banner ------------------------
    @property
    def warning_active(self) -> bool:
        return self.state == ACTIVE

    @property
    def event_open(self) -> bool:
        return self.state != IDLE

    @property
    def duration(self) -> float:
        if self.first_seen is None or self.last_seen is None:
            return 0.0
        return self.last_seen - self.first_seen

    @property
    def mean_confidence(self) -> float:
        return self.confidence_sum / self.frames_seen if self.frames_seen else 0.0

    @property
    def candidate_hits(self) -> int:
        return sum(1 for h in self.history if h is not None)

    # ------------------------------------------------------------------------
    def _seen(self, now: float, detection: PhoneDetection) -> None:
        self.last_seen = now
        self.last_box = detection.box
        self.frames_seen += 1
        self.confidence_sum += detection.confidence
        self.peak_confidence = max(self.peak_confidence, detection.confidence)

    def _confirm(self, now: float, detections: List[PhoneDetection]) -> bool:
        """Add this detection round to the history; True when K close-together strong hits."""
        strong = [d for d in detections if d.confidence >= self.settings.phone_confidence_threshold]
        if not strong:
            self.history.append(None)
            return False
        best = strong[0]
        previous = next((h for h in reversed(self.history) if h is not None), None)
        if previous is not None and _far_apart(previous[1], best.box, self.settings.phone_max_jump):
            self.history.clear()       # a box somewhere else: start a new candidate
        self.history.append((now, best.box, best))
        return self.candidate_hits >= self.settings.phone_confirm_hits

    def update(self, now: float, detections: List[PhoneDetection]) -> Optional[str]:
        s = self.settings
        if self.state == ACTIVE:
            if detections:                   # tracking: the lower threshold is enough
                self._seen(now, detections[0])
                return None
            if now - self.last_seen >= s.phone_clear_seconds:
                self.state = COOLDOWN
                self.history.clear()
                return "hidden"
            return None

        confirmed = self._confirm(now, detections)
        if confirmed:
            hits = [h for h in self.history if h is not None]
            if self.state == IDLE:
                self._new_event()
                self.first_seen = hits[0][0]
                self.confirmed_hits = len(hits)
                event = "opened"
            else:
                self.reappearances += 1
                event = "resumed"
            for _, _, detection in hits:
                self.frames_seen += 1
                self.confidence_sum += detection.confidence
                self.peak_confidence = max(self.peak_confidence, detection.confidence)
            self.last_seen, self.last_box = now, hits[-1][1]
            self.state = ACTIVE
            self.history.clear()
            return event
        if self.state == COOLDOWN and now - self.last_seen >= s.phone_cooldown_seconds:
            self.state = IDLE
            self.history.clear()
            return "closed"
        return None
