"""
config.py
=========
Central configuration for the Examora student face verification system.

Every tunable value lives in `Settings`. Paths are resolved from the project
directory (the folder that contains `main.py`), never from the terminal's
current directory, so the application works no matter where it is started.

To change a value permanently, edit the default below. To change it for one
run, use the command-line options of `main.py` (see README.md) or create a
modified copy in code with `settings.with_overrides(name=value)`.
"""

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_DIRECTIONS = ("LEFT", "RIGHT")
GAZE_DIRECTIONS = ("LEFT", "RIGHT", "DOWN", "UP", "AWAY")
PHONE_PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "auto": ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
}


def deepface_weights_dir() -> Path:
    """Folder where DeepFace stores downloaded model weights (honours DEEPFACE_HOME)."""
    home = Path(os.environ.get("DEEPFACE_HOME", str(Path.home())))
    return home / ".deepface" / "weights"


def _default_yunet_path() -> Path:
    return deepface_weights_dir() / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class Settings:
    # ---- Paths ------------------------------------------------------------------
    reference_image: Path = PROJECT_ROOT / "image" / "test2.jpeg"   # registered student photo
    log_file: Path = PROJECT_ROOT / "logs" / "examora_events.csv"
    yunet_model: Path = field(default_factory=_default_yunet_path)  # landmark face detector

    # ---- Camera -------------------------------------------------------------------
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    max_consecutive_read_failures: int = 60      # ~ a few seconds of failed reads -> stop

    # ---- Exam monitoring schedule -------------------------------------------------
    # The exam is divided into consecutive intervals of this length, counted from the
    # start of monitoring. Exactly ONE identity verification runs in each interval, at
    # a random moment drawn independently per interval (schedule.py). The moment is
    # never displayed or logged before it happens.
    identity_check_interval: float = 300.0
    verification_min_gap_seconds: float = 15.0   # no check sooner than this after the last one
    verification_end_margin_seconds: float = 10.0  # leave time to finish inside the interval
    verification_face_wait_seconds: float = 10.0   # at the moment: wait this long for a clear face
    verification_max_retries: int = 3            # extra attempts in the same interval
    mismatch_confirmation_run: bool = True       # a FAILED check is confirmed by a second run
    no_face_grace_seconds: float = 5.0           # no face this long -> FACE_MISSING incident
    multiple_face_grace_seconds: float = 3.0     # >1 face this long -> MULTIPLE_FACES incident
    # >1 face CONTINUOUSLY this long -> EXAM_TERMINATED (the exam ends). None disables it.
    # Flicker shorter than clear_tolerance_seconds does not reset the timer.
    multiple_face_terminate_seconds: Optional[float] = 10.0
    clear_tolerance_seconds: float = 0.7         # ignore detector flicker shorter than this
    failed_recheck_seconds: float = 10.0         # confirmation run this long after a FAILED check
    inconclusive_recheck_seconds: float = 15.0   # retry this long after an INCONCLUSIVE one

    # ---- Pre-exam verification ----------------------------------------------------
    initial_stable_seconds: float = 1.0          # usable face this long before starting
    pre_exam_retry_cooldown: float = 5.0         # pause between failed pre-exam attempts
    max_pre_exam_attempts: int = 3               # then: blocked, proctor review required

    # ---- Identity verification (DeepFace + ArcFace) -------------------------------
    model_name: str = "ArcFace"
    identity_detector_backend: str = "opencv"    # DeepFace detector used for ArcFace alignment
    distance_metric: str = "cosine"
    identity_threshold: Optional[float] = None   # None = DeepFace's pre-tuned value (0.68)
    mismatch_retries: int = 2                    # extra attempts with fresh frames
    retry_delay_seconds: float = 2.0             # wait before each retry so the frame is new
    confirmed_mismatches_required: int = 2       # genuine mismatches needed to confirm
    capture_timeout_seconds: float = 10.0        # max wait for a usable frame
    latest_frame_max_age_seconds: float = 2.0    # "latest" frame must be this recent

    # ---- Passive anti-spoofing (DeepFace Fasnet / MiniFASNet) ----------------------
    pad_enabled: bool = True
    pad_frames: int = 5                          # frames scored per passive check
    pad_frame_gap_seconds: float = 0.15          # spacing between those frames
    # LIVE only if EVERY scored frame reaches this live probability. Evidence from this
    # workspace's logs (2026-10-24): live sessions scored 0.994-0.999 on every frame;
    # the photo session that was wrongly accepted scored 0.47-0.93. Re-calibrate with
    # `python -m examora.padprobe` for your camera and room.
    pad_live_threshold: float = 0.95
    pad_spoof_threshold: float = 0.35            # mean live probability <= this -> SPOOF
    # A real camera never delivers identical frames (sensor noise, micro-movement).
    # If the face crops differ by less than this (mean abs grey level), a LIVE
    # verdict is downgraded to UNCERTAIN -> challenge. Catches frozen/injected stills.
    pad_static_feed_max_diff: float = 0.25
    # There is deliberately NO option to pass a check without a LIVE PAD result: a
    # head-turn challenge alone never authorises a student.

    # ---- Head-turn challenge ---------------------------------------------------------
    # The FIRST (pre-exam) validation always requires a randomised head-turn challenge
    # IN ADDITION to passive PAD = LIVE before and after it. If landmarks are
    # unavailable the exam cannot start.
    pre_exam_challenge_required: bool = True
    # During the exam the challenge is conditional: only after an UNCERTAIN PAD result,
    # and the PAD recheck after the challenge must then be LIVE.
    challenge_on_suspicion_during_exam: bool = True
    challenge_directions: Tuple[str, ...] = VALID_DIRECTIONS
    challenge_timeout_seconds: float = 10.0      # whole challenge must finish in this time
    challenge_max_attempts: int = 2              # new random direction for each attempt
    challenge_yaw_threshold: float = 0.22        # |yaw ratio| needed to count as turned
    frontal_yaw_max: float = 0.10                # |yaw ratio| below this counts as frontal
    challenge_hold_frames: int = 3               # consecutive frames needed per step
    challenge_face_lost_seconds: float = 0.8     # face missing this long -> challenge failed
    # Face continuity from the start of a run until its last check: the run is aborted
    # if the face disappears for longer than this, or jumps further than this fraction
    # of its width between two consecutive frames (e.g. a photo swapped in).
    continuity_max_gap_seconds: float = 0.5
    continuity_max_jump: float = 0.6
    # +1.0 for normal (non-mirrored) webcams. Use -1.0 if your camera driver already
    # mirrors the image and "turn left" is detected as "right" (see README).
    yaw_sign: float = 1.0

    # ---- Face detection and image quality ------------------------------------------
    detector_score_threshold: float = 0.80       # YuNet confidence
    min_face_pixels: int = 60                    # smaller detections are ignored
    min_usable_face_pixels: int = 110            # face must be at least this big to verify
    min_brightness: float = 50.0                 # mean grey level of the face (0-255)
    max_brightness: float = 210.0
    min_sharpness: float = 20.0                  # Laplacian variance; lower = blurrier
    quality_roi_size: int = 160

    # ---- Mobile phone detection (YOLO11 ONNX, COCO class "cell phone") ---------------
    # Runs on its own thread during MONITORING only. No image is ever saved.
    # Measured on COCO val2017 (README): phones >= 1% of the image / false alarms on
    # images with look-alike objects (remote, mouse, keyboard, book, laptop):
    #   yolo11n_480x640 @0.40   58.8% / 0.9%    68-78 ms per frame on 1 CPU thread (default)
    #   yolo11s_480x640 @0.40   67.0% / 2.1%    ~205 ms (more phones found; use with a GPU)
    #   previous yolo11n 640x640 @0.45 was 56.7% / 1.4% at 102 ms
    phone_detection_enabled: bool = True
    phone_model: Path = PROJECT_ROOT / "models" / "yolo11n_480x640.onnx"
    phone_class_id: int = 67                     # "cell phone" in the 80 COCO classes
    # Hysteresis: a detection must reach phone_confidence_threshold to START an event,
    # but an event that is already confirmed stays alive down to phone_track_threshold
    # (a phone turned slightly in the hand scores lower without disappearing).
    phone_confidence_threshold: float = 0.40
    phone_track_threshold: float = 0.30
    phone_nms_threshold: float = 0.45
    phone_min_box_fraction: float = 0.002        # box area / frame area; specks are ignored
    # Look-alike rejection: a "phone" box is dropped when the SAME box scores higher for
    # one of these COCO classes (63 laptop, 64 mouse, 65 remote, 66 keyboard, 73 book).
    phone_lookalike_classes: Tuple[int, ...] = (63, 64, 65, 66, 73)
    phone_interval_seconds: float = 0.25         # detection rate (frames in between are skipped)
    phone_confirm_window: int = 5                # look at the last N detections ...
    phone_confirm_hits: int = 3                  # ... and confirm when K of them saw a phone
    phone_max_jump: float = 1.5                  # confirming hits must stay this close (box sizes)
    phone_clear_seconds: float = 3.0             # no phone this long -> warning banner off
    # Cooldown: a phone that re-appears within this time after the banner went off is the
    # SAME event (no second PHONE_DETECTED, no second warning). The event is closed
    # (PHONE_CLEARED, with its total duration) only after this much time without a phone.
    phone_cooldown_seconds: float = 15.0
    # onnxruntime threads. 1 keeps the preview loop and ArcFace at their normal speed
    # (with 2 threads the loop's p95 rose from 24 to 37 ms for a ~15% faster detection).
    phone_inference_threads: int = 1
    # "cpu" (default, tested), "cuda" (needs onnxruntime-gpu + CUDA/cuDNN), "directml"
    # (needs onnxruntime-directml) or "auto" (best available). Falls back to CPU.
    phone_execution_provider: str = "cpu"

    # ---- Eye tracking (MediaPipe Face Landmarker: iris, head pose, blendshapes) -------
    # Runs on its own thread during MONITORING, paused during a head-turn challenge.
    gaze_tracking_enabled: bool = True
    gaze_model: Path = PROJECT_ROOT / "models" / "face_landmarker.task"
    gaze_interval_seconds: float = 0.1           # about 10 samples per second (~15 ms each)
    # The first seconds of monitoring set the student's own "looking at the screen"
    # baseline (camera position differs per laptop), so thresholds are relative to it.
    gaze_calibration_seconds: float = 3.0
    gaze_calibration_max_yaw: float = 0.35       # ignore clearly turned heads while calibrating
    # Continuous time off-screen before an incident, per direction (configurable).
    gaze_side_seconds: float = 4.0               # LEFT / RIGHT
    gaze_down_seconds: float = 6.0               # DOWN (keyboard, desk, lap)
    gaze_up_seconds: float = 8.0                 # UP (only if "UP" is flagged below)
    gaze_away_seconds: float = 3.0               # head turned far away from the screen
    gaze_flagged_directions: Tuple[str, ...] = ("LEFT", "RIGHT", "DOWN", "AWAY")
    # A short look back at the screen (or a blink) shorter than this does not end
    # an off-screen episode, so glancing back briefly cannot reset the timer.
    gaze_return_tolerance_seconds: float = 0.8
    # Direction limits, relative to the baseline. Gaze = head + eyes, so a head
    # turn compensated by the eyes (still reading the screen) is not flagged.
    gaze_head_yaw_limit: float = 0.30            # yaw ratio (same unit as the challenge)
    gaze_iris_limit: float = 0.12                # iris offset along the eye (0.5 = centre)
    gaze_head_pitch_limit: float = 0.15          # nose position between eyes and mouth
    gaze_eye_vertical_limit: float = 0.35        # blendshape eyeLookDown - eyeLookUp
    gaze_away_yaw: float = 0.55                  # head yaw beyond this = AWAY
    gaze_blink_threshold: float = 0.50           # blendshape eyeBlink: eyes closed
    gaze_eyes_closed_seconds: float = 1.0        # closed longer than a blink -> counts as DOWN

    # ---- Violation evidence (Program 2 only, evidence.py) ------------------------------
    # For every registered violation: a JPG screenshot and an MP4 clip (5 s before,
    # 7 s after), saved under image/exam_<id>/student_<id>/ with violations.json.
    evidence_enabled: bool = True
    evidence_dir: Path = PROJECT_ROOT / "image"
    evidence_pre_seconds: float = 5.0            # rolling buffer kept before a violation
    evidence_post_seconds: float = 7.0           # recording after the violation
    evidence_fps: float = 15.0                   # frames kept per second for the clips
    evidence_max_clip_seconds: float = 30.0      # hard cap when a violation is extended
    evidence_jpeg_quality: int = 95

    # -------------------------------------------------------------------------------
    def with_overrides(self, **changes) -> "Settings":
        """Return a copy with some values replaced (unknown names raise TypeError)."""
        return replace(self, **changes)

    def validate(self) -> List[str]:
        """Return a list of configuration problems (empty list = valid)."""
        errors: List[str] = []

        def positive(name: str) -> None:
            if getattr(self, name) <= 0:
                errors.append(f"{name} must be > 0 (got {getattr(self, name)})")

        def non_negative(name: str) -> None:
            if getattr(self, name) < 0:
                errors.append(f"{name} must be >= 0 (got {getattr(self, name)})")

        def probability(name: str) -> None:
            if not 0.0 <= getattr(self, name) <= 1.0:
                errors.append(f"{name} must be between 0 and 1 (got {getattr(self, name)})")

        for name in ("frame_width", "frame_height", "max_consecutive_read_failures",
                     "identity_check_interval", "no_face_grace_seconds",
                     "multiple_face_grace_seconds", "failed_recheck_seconds",
                     "inconclusive_recheck_seconds", "verification_face_wait_seconds",
                     "max_pre_exam_attempts", "capture_timeout_seconds",
                     "latest_frame_max_age_seconds", "pad_frames",
                     "challenge_timeout_seconds", "challenge_max_attempts",
                     "challenge_hold_frames", "challenge_face_lost_seconds",
                     "continuity_max_gap_seconds", "continuity_max_jump",
                     "min_face_pixels", "min_usable_face_pixels", "quality_roi_size"):
            positive(name)
        for name in ("camera_index", "clear_tolerance_seconds", "initial_stable_seconds",
                     "pre_exam_retry_cooldown", "mismatch_retries", "retry_delay_seconds",
                     "pad_frame_gap_seconds", "pad_static_feed_max_diff", "min_sharpness"):
            non_negative(name)
        for name in ("pad_live_threshold", "pad_spoof_threshold", "detector_score_threshold"):
            probability(name)

        if self.pad_spoof_threshold >= self.pad_live_threshold:
            errors.append("pad_spoof_threshold must be lower than pad_live_threshold")
        if not 1 <= self.confirmed_mismatches_required <= 1 + self.mismatch_retries:
            errors.append("confirmed_mismatches_required must be between 1 and "
                          "1 + mismatch_retries")
        if self.frontal_yaw_max <= 0 or self.challenge_yaw_threshold <= self.frontal_yaw_max:
            errors.append("need 0 < frontal_yaw_max < challenge_yaw_threshold")
        if not self.challenge_directions or any(
                d not in VALID_DIRECTIONS for d in self.challenge_directions):
            errors.append(f"challenge_directions must be a non-empty subset of {VALID_DIRECTIONS}")
        if self.yaw_sign not in (1.0, -1.0):
            errors.append("yaw_sign must be 1.0 or -1.0")
        if self.min_brightness >= self.max_brightness:
            errors.append("min_brightness must be lower than max_brightness")
        if self.min_usable_face_pixels < self.min_face_pixels:
            errors.append("min_usable_face_pixels must be >= min_face_pixels")
        if self.identity_threshold is not None and self.identity_threshold <= 0:
            errors.append("identity_threshold must be > 0 or None")
        for name in ("evidence_pre_seconds", "evidence_post_seconds", "evidence_fps",
                     "evidence_max_clip_seconds"):
            positive(name)
        if not 1 <= self.evidence_jpeg_quality <= 100:
            errors.append("evidence_jpeg_quality must be between 1 and 100")
        if self.evidence_max_clip_seconds < self.evidence_pre_seconds + self.evidence_post_seconds:
            errors.append("evidence_max_clip_seconds must be >= pre + post seconds")
        if (self.multiple_face_terminate_seconds is not None
                and self.multiple_face_terminate_seconds <= self.multiple_face_grace_seconds):
            errors.append("multiple_face_terminate_seconds must be longer than "
                          "multiple_face_grace_seconds (or None to disable)")

        for name in ("phone_interval_seconds", "phone_confirm_window", "phone_confirm_hits",
                     "phone_clear_seconds", "phone_inference_threads", "gaze_interval_seconds",
                     "gaze_calibration_seconds", "gaze_side_seconds", "gaze_down_seconds",
                     "gaze_up_seconds", "gaze_away_seconds", "gaze_head_yaw_limit",
                     "gaze_iris_limit", "gaze_head_pitch_limit", "gaze_eye_vertical_limit",
                     "gaze_away_yaw", "gaze_eyes_closed_seconds", "gaze_calibration_max_yaw"):
            positive(name)
        non_negative("gaze_return_tolerance_seconds")
        for name in ("phone_confidence_threshold", "phone_nms_threshold",
                     "phone_min_box_fraction", "gaze_blink_threshold"):
            probability(name)
        if not 0 <= self.phone_class_id < 80:
            errors.append("phone_class_id must be a COCO class index (0-79)")
        if self.phone_confirm_hits > self.phone_confirm_window:
            errors.append("phone_confirm_hits must be <= phone_confirm_window")
        if self.phone_track_threshold > self.phone_confidence_threshold:
            errors.append("phone_track_threshold must be <= phone_confidence_threshold")
        if self.phone_cooldown_seconds < self.phone_clear_seconds:
            errors.append("phone_cooldown_seconds must be >= phone_clear_seconds")
        if self.phone_execution_provider not in PHONE_PROVIDERS:
            errors.append(f"phone_execution_provider must be one of {tuple(PHONE_PROVIDERS)}")
        positive("phone_max_jump")
        for name in ("verification_min_gap_seconds", "verification_end_margin_seconds",
                     "verification_max_retries"):
            non_negative(name)
        if (self.verification_min_gap_seconds + self.verification_end_margin_seconds
                >= self.identity_check_interval):
            errors.append("verification_min_gap_seconds + verification_end_margin_seconds must "
                          "be shorter than identity_check_interval")
        probability("phone_track_threshold")
        if any(d not in GAZE_DIRECTIONS for d in self.gaze_flagged_directions):
            errors.append(f"gaze_flagged_directions must be a subset of {GAZE_DIRECTIONS}")
        return errors

    def describe(self) -> str:
        """One line per setting, useful for the start-up banner and debugging."""
        return "\n".join(f"  {f.name} = {getattr(self, f.name)!r}" for f in fields(self))


DEFAULT_SETTINGS = Settings()
