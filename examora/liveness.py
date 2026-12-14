"""
liveness.py
===========
Face anti-spoofing: passive presentation attack detection (PAD) and the
conditional, randomised head-turn challenge.

Passive PAD
-----------
Uses DeepFace's "Fasnet" spoofing model: Minivision's Silent-Face-Anti-Spoofing
MiniFASNetV2 (face crop scaled 2.7x) + MiniFASNetV1SE (scaled 4.0x), 80x80
inputs, run through onnxruntime. Each network outputs a softmax over 3 classes;
class 1 = real face, classes 0 and 2 = the two spoof classes of the original
training data. The per-frame live probability is the average of the two
networks' class-1 outputs. Over several fresh frames:

    EVERY frame >= pad_live_threshold   -> LIVE
    mean <= pad_spoof_threshold         -> SPOOF
    otherwise                           -> UNCERTAIN
    model missing / failed / no frames  -> UNAVAILABLE

Using the minimum (not the mean) means one photo-like frame is enough to
withhold LIVE.

Additionally, if the face crops of those frames are (almost) identical, a
LIVE verdict is downgraded to UNCERTAIN: a real camera always shows sensor
noise and micro-movement, whereas a still image injected as the camera feed
does not (Fasnet alone rated such a still as LIVE during testing).

UNAVAILABLE is never turned into LIVE. These models are imperfect, so the
result is evidence, not proof: lighting, camera quality and distance affect
the score, and a high-quality replay may still pass.

Head-turn challenge
-------------------
Mandatory during the first (pre-exam) validation, conditional afterwards (see
flow.py). The direction is chosen at random by select_challenge_direction().
Driven frame by frame from the main thread (it only needs landmark maths):
  1. CENTER  - look straight at the camera (frontal for N frames)
  2. TURN    - turn the head in the randomly chosen direction (N frames)
  3. RETURN  - look back at the camera (N frames)
It fails on timeout, on the wrong direction, if a second face appears, or if
the face is lost for too long. Without landmarks it reports UNAVAILABLE.
"""

import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import Settings


# =============================================================================
# PASSIVE PAD
# =============================================================================


class LivenessStatus(Enum):
    LIVE = "LIVE"
    SPOOF = "SPOOF"
    UNCERTAIN = "UNCERTAIN"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class LivenessResult:
    status: LivenessStatus
    score: Optional[float] = None    # LOWEST per-frame live probability (0..1)
    detail: str = ""
    frames_used: int = 0
    frame_scores: List[float] = field(default_factory=list)


def classify_live_probabilities(probabilities: Sequence[float], live_threshold: float,
                                spoof_threshold: float) -> LivenessResult:
    """Turn per-frame live probabilities into one LivenessResult (pure function)."""
    if not probabilities:
        return LivenessResult(LivenessStatus.UNAVAILABLE, None, "no frames were scored", 0)
    mean = sum(probabilities) / len(probabilities)
    lowest, highest = min(probabilities), max(probabilities)
    per_frame = ",".join(f"{p:.3f}" for p in probabilities)
    detail = (f"live probability min {lowest:.3f} / mean {mean:.3f} / max {highest:.3f} "
              f"over {len(probabilities)} frame(s) [{per_frame}]; LIVE needs every frame "
              f">= {live_threshold:.2f}")
    if lowest >= live_threshold:
        status = LivenessStatus.LIVE
    elif mean <= spoof_threshold:
        status = LivenessStatus.SPOOF
    else:
        status = LivenessStatus.UNCERTAIN
    return LivenessResult(status, lowest, detail, len(probabilities), list(probabilities))


def face_motion(frames: List) -> Optional[float]:
    """Largest mean absolute grey-level change between consecutive face crops."""
    crops = []
    for frame in frames:
        x, y, w, h = (int(v) for v in frame.box)
        roi = frame.image[max(0, y):y + h, max(0, x):x + w]
        if roi.size == 0:
            return None
        crops.append(cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32))
    if len(crops) < 2:
        return None
    return max(float(np.mean(np.abs(a - b))) for a, b in zip(crops, crops[1:]))


class PassiveLivenessChecker:
    """Wraps DeepFace's Fasnet model. Load it in the background thread."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.state = "DISABLED" if not settings.pad_enabled else "NOT_LOADED"
        self.error = "disabled in configuration" if not settings.pad_enabled else ""
        self._model = None
        self._use_onnx_internals = False

    @property
    def available(self) -> bool:
        return self.state == "READY"

    def load(self) -> bool:
        if self.state == "DISABLED":
            return False
        try:
            from deepface import DeepFace
            self._model = DeepFace.build_model(model_name="Fasnet", task="spoofing")
            self._use_onnx_internals = (hasattr(self._model, "first_model")
                                        and hasattr(self._model, "second_model"))
            self.state = "READY"
            return True
        except Exception as exc:
            traceback.print_exc()
            self.state = "FAILED"
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    MODEL_DESCRIPTION = ("DeepFace Fasnet = MiniFASNetV2 (2.7x crop) + MiniFASNetV1SE "
                         "(4.0x crop), 3-class softmax, class 1 = real")

    def raw_scores(self, image, box) -> Optional[Dict[str, List[float]]]:
        """Both networks' raw 3-class softmax outputs, or None if not accessible."""
        if not (self.available and self._use_onnx_internals):
            return None
        from deepface.commons.onnx_utils import run_session
        from deepface.models.spoofing.FasNetUtils import crop
        x, y, w, h = (int(v) for v in box)
        first = run_session(self._model.first_model, crop(image, (x, y, w, h), 2.7, 80, 80))
        second = run_session(self._model.second_model, crop(image, (x, y, w, h), 4, 80, 80))
        return {"MiniFASNetV2": [float(v) for v in first[0]],
                "MiniFASNetV1SE": [float(v) for v in second[0]]}

    def live_probability(self, image, box) -> float:
        """Probability (0..1) that the face in `box` is a real, live face."""
        x, y, w, h = (int(v) for v in box)
        if self._use_onnx_internals:
            try:
                raw = self.raw_scores(image, (x, y, w, h))
                # class 1 = real face; average of the two networks
                return (raw["MiniFASNetV2"][1] + raw["MiniFASNetV1SE"][1]) / 2.0
            except (ImportError, AttributeError, TypeError):
                self._use_onnx_internals = False     # different DeepFace build: use public API
        is_real, score = self._model.analyze(image, (x, y, w, h))
        score = float(score)
        # analyze() only returns the winning class score. When "real" did not win,
        # its probability is at most min(score, 1 - score): a conservative bound.
        return score if is_real else min(score, 1.0 - score)

    def assess(self, frames: List) -> LivenessResult:
        """Score CapturedFrame objects (image + box) and classify the result."""
        if not self.available:
            return LivenessResult(LivenessStatus.UNAVAILABLE, None,
                                  f"passive PAD unavailable: {self.error or self.state}")
        probabilities, errors = [], []
        for frame in frames:
            try:
                probabilities.append(self.live_probability(frame.image, frame.box))
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        if not probabilities:
            reason = errors[0] if errors else "no usable frames"
            return LivenessResult(LivenessStatus.UNAVAILABLE, None, f"PAD failed: {reason}")
        result = classify_live_probabilities(probabilities, self.settings.pad_live_threshold,
                                             self.settings.pad_spoof_threshold)
        motion = face_motion(frames)
        if (result.status is LivenessStatus.LIVE and motion is not None
                and motion < self.settings.pad_static_feed_max_diff):
            result.status = LivenessStatus.UNCERTAIN
            result.detail += (f"; downgraded: frames are near-identical (motion {motion:.3f}), "
                              "possible frozen or injected still image")
        elif motion is not None:
            result.detail += f"; frame motion {motion:.2f}"
        if errors:
            result.detail += f"; {len(errors)} frame(s) failed"
        return result


# =============================================================================
# HEAD-TURN CHALLENGE
# =============================================================================


class ChallengeStatus(Enum):
    CENTER = "CENTER"
    TURN = "TURN"
    RETURN = "RETURN"
    PASSED = "PASSED"
    FAILED = "FAILED"
    UNAVAILABLE = "UNAVAILABLE"


TERMINAL_CHALLENGE_STATES = (ChallengeStatus.PASSED, ChallengeStatus.FAILED,
                             ChallengeStatus.UNAVAILABLE)

SUPPORTED_DIRECTIONS = ("LEFT", "RIGHT")


def select_challenge_direction(rng, directions: Sequence[str]) -> str:
    """Pick a random supported direction (rng should be random.SystemRandom in production)."""
    choices = [d for d in directions if d in SUPPORTED_DIRECTIONS]
    if not choices:
        raise ValueError(f"no supported challenge direction in {tuple(directions)!r}")
    return rng.choice(choices)


class HeadTurnChallenge:
    """State machine for one head-turn attempt. Feed it every frame via update()."""

    def __init__(self, direction: str, settings: Settings, started_at: Optional[float] = None,
                 landmarks_available: bool = True):
        if direction not in SUPPORTED_DIRECTIONS:
            raise ValueError(f"invalid direction {direction!r}")
        self.direction = direction
        self.settings = settings
        self.started_at = time.monotonic() if started_at is None else started_at
        self.finished_at: Optional[float] = None
        self.detail = ""
        self.peak_turn = 0.0          # largest movement in the requested direction
        self._streak = 0
        self._wrong_streak = 0
        self._lost_since: Optional[float] = None
        if landmarks_available:
            self.status = ChallengeStatus.CENTER
        else:
            self.status = ChallengeStatus.UNAVAILABLE
            self.finished_at = self.started_at
            self.detail = "facial landmarks unavailable (YuNet detector not loaded)"

    @property
    def finished(self) -> bool:
        return self.status in TERMINAL_CHALLENGE_STATES

    @property
    def prompt(self) -> str:
        if self.status is ChallengeStatus.CENTER:
            return "LOOK STRAIGHT AT THE CAMERA"
        if self.status is ChallengeStatus.TURN:
            return f"SLOWLY TURN YOUR HEAD {self.direction}"
        if self.status is ChallengeStatus.RETURN:
            return "NOW LOOK BACK AT THE CAMERA"
        return ""

    def remaining(self, now: float) -> float:
        return max(0.0, self.settings.challenge_timeout_seconds - (now - self.started_at))

    def _signed(self, yaw: float) -> float:
        """Positive = movement in the requested direction (student's point of view)."""
        value = yaw * self.settings.yaw_sign
        return value if self.direction == "LEFT" else -value

    def _finish(self, status: ChallengeStatus, now: float, detail: str) -> ChallengeStatus:
        self.status = status
        self.finished_at = now
        self.detail = detail
        return status

    def update(self, now: float, face_count: int, yaw: Optional[float]) -> ChallengeStatus:
        if self.finished:
            return self.status
        s = self.settings
        if now - self.started_at > s.challenge_timeout_seconds:
            return self._finish(ChallengeStatus.FAILED, now,
                                f"timed out during step {self.status.value} "
                                f"(peak turn {self.peak_turn:.2f})")
        if face_count > 1:
            return self._finish(ChallengeStatus.FAILED, now, "more than one face during challenge")

        if face_count == 0 or yaw is None:
            self._streak = self._wrong_streak = 0
            if self._lost_since is None:
                self._lost_since = now
            elif now - self._lost_since >= s.challenge_face_lost_seconds:
                return self._finish(ChallengeStatus.FAILED, now,
                                    f"face lost for {now - self._lost_since:.1f}s")
            return self.status
        self._lost_since = None

        turn = self._signed(yaw)
        self.peak_turn = max(self.peak_turn, turn)
        frontal = abs(yaw) <= s.frontal_yaw_max

        if self.status is ChallengeStatus.CENTER:
            self._streak = self._streak + 1 if frontal else 0
            if self._streak >= s.challenge_hold_frames:
                self.status, self._streak = ChallengeStatus.TURN, 0
        elif self.status is ChallengeStatus.TURN:
            if turn >= s.challenge_yaw_threshold:
                self._streak += 1
                self._wrong_streak = 0
            elif turn <= -s.challenge_yaw_threshold:
                self._wrong_streak += 1
                self._streak = 0
            else:
                self._streak = self._wrong_streak = 0
            if self._wrong_streak >= s.challenge_hold_frames:
                return self._finish(ChallengeStatus.FAILED, now,
                                    f"head turned the wrong way (asked {self.direction})")
            if self._streak >= s.challenge_hold_frames:
                self.status, self._streak = ChallengeStatus.RETURN, 0
        elif self.status is ChallengeStatus.RETURN:
            self._streak = self._streak + 1 if frontal else 0
            if self._streak >= s.challenge_hold_frames:
                return self._finish(ChallengeStatus.PASSED, now,
                                    f"turned {self.direction} (peak {self.peak_turn:.2f}) "
                                    f"and returned in {now - self.started_at:.1f}s")
        return self.status
