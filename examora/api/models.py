"""
api/models.py
=============
Loading the EXISTING models once per server process and sharing them safely
between student sessions. No model, weight, threshold or decision rule is
changed here; only who owns the loaded object.

  ArcFace + Fasnet (MiniFASNet)  DeepFace already caches built models per process
                                 (deepface.modules.modeling.cached_models). They are
                                 built once at start-up (warm_up) so no student waits.
                                 Calls into DeepFace are serialised with one lock: the
                                 shared models / OpenCV detector are not documented as
                                 thread-safe, and a pre-exam check is short.
                                 Each session still embeds ITS OWN registered photo.
  YOLO11 phone detector          one onnxruntime session for every student
                                 (InferenceSession.run is thread-safe), instead of one
                                 per student. The per-student PhoneTracker (multi-frame
                                 confirmation, cooldown) stays per session.
  MediaPipe Face Landmarker      stays ONE PER SESSION: it runs in VIDEO mode and keeps
                                 per-stream tracking state, so it cannot be shared.
  YuNet face detector            one per session (cheap; it keeps its input size).
"""

import threading
import time
import traceback
from typing import Dict, List, Optional

from ..config import Settings
from ..identity import IdentityAttempt, IdentityVerifier
from ..liveness import LivenessResult, PassiveLivenessChecker
from ..phone import PhoneDetection, PhoneDetector
from ..worker import VerificationWorker

DEEPFACE_LOCK = threading.RLock()


class SerializedIdentityVerifier(IdentityVerifier):
    """The existing ArcFace verifier; DeepFace calls run one at a time per process."""

    def load(self) -> bool:
        with DEEPFACE_LOCK:
            return super().load()

    def compare(self, image, number: int = 1) -> IdentityAttempt:
        with DEEPFACE_LOCK:
            return super().compare(image, number)


class SerializedLivenessChecker(PassiveLivenessChecker):
    """The existing Fasnet (MiniFASNetV2 + MiniFASNetV1SE) check, serialised."""

    def load(self) -> bool:
        with DEEPFACE_LOCK:
            return super().load()

    def assess(self, frames: List) -> LivenessResult:
        with DEEPFACE_LOCK:
            return super().assess(frames)


def api_worker(settings: Settings, frames, stop_event: threading.Event) -> VerificationWorker:
    """Devices.worker for the server: the existing VerificationWorker with the
    serialised DeepFace wrappers (same models, same per-session reference photo)."""
    return VerificationWorker(settings, frames, stop_event,
                              identity=SerializedIdentityVerifier(settings),
                              liveness=SerializedLivenessChecker(settings))


class SharedPhoneDetector:
    """One loaded PhoneDetector (YOLO11 ONNX) for the whole process."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self.detector: Optional[PhoneDetector] = None

    def get(self) -> PhoneDetector:
        with self._lock:
            if self.detector is None:
                detector = PhoneDetector(self.settings)
                detector.load()
                self.detector = detector
            return self.detector

    def handle(self) -> "PhoneModelHandle":
        return PhoneModelHandle(self)


class PhoneModelHandle:
    """What one session's phone AnalyserThread sees: the PhoneDetector interface
    (load / analyse / close / available / state / error) backed by the shared model.
    close() releases only this session's use of it."""

    def __init__(self, shared: SharedPhoneDetector):
        self._shared = shared
        self._detector: Optional[PhoneDetector] = None
        self.available, self.state, self.error = False, "NOT_LOADED", ""

    @property
    def MODEL_DESCRIPTION(self) -> str:          # noqa: N802 (same name as PhoneDetector)
        detector = self._detector or self._shared.detector
        return detector.MODEL_DESCRIPTION if detector else PhoneDetector.MODEL_DESCRIPTION

    def load(self) -> bool:
        detector = self._shared.get()
        self._detector = detector
        self.available, self.state, self.error = detector.available, detector.state, detector.error
        return self.available

    def analyse(self, image, timestamp: float) -> List[PhoneDetection]:
        return self._detector.detect(image)

    def close(self) -> None:
        self._detector = None
        self.available, self.state = False, "CLOSED"


class ModelRegistry:
    """Start-up warm-up and the shared models' status for /health."""

    def __init__(self, settings: Settings, share_phone_model: bool = True):
        self.settings = settings
        self.phone = SharedPhoneDetector(settings) if share_phone_model else None
        self.status: Dict[str, str] = {"arcface": "NOT_LOADED", "fasnet": "NOT_LOADED",
                                       "phone_yolo11": "NOT_LOADED" if self.phone else "PER_SESSION",
                                       "face_landmarker": "PER_SESSION",
                                       "yunet": "PER_SESSION"}
        self.errors: Dict[str, str] = {}
        self.ready = threading.Event()
        self.seconds = 0.0

    def warm_up(self) -> None:
        """Build the DeepFace models and the shared YOLO11 session (background thread)."""
        started = time.monotonic()
        try:
            try:
                from deepface import DeepFace
                with DEEPFACE_LOCK:
                    DeepFace.build_model(model_name=self.settings.model_name)
                self.status["arcface"] = "READY"
            except Exception as exc:
                traceback.print_exc()
                self.status["arcface"], self.errors["arcface"] = "FAILED", str(exc)
            if self.settings.pad_enabled:
                checker = PassiveLivenessChecker(self.settings)
                with DEEPFACE_LOCK:
                    checker.load()       # DeepFace.build_model("Fasnet"): cached afterwards
                self.status["fasnet"] = checker.state
                if checker.error:
                    self.errors["fasnet"] = checker.error
            else:
                self.status["fasnet"] = "DISABLED"
            if self.phone is not None and self.settings.phone_detection_enabled:
                detector = self.phone.get()
                self.status["phone_yolo11"] = detector.state
                if detector.error:
                    self.errors["phone_yolo11"] = detector.error
        finally:
            self.seconds = time.monotonic() - started
            self.ready.set()

    def install(self, session) -> None:
        """session_hook for monitoring sessions: use the shared YOLO11 model."""
        phone = session.proctoring.phone
        if self.phone is not None and phone is not None:
            phone.thread.model = self.phone.handle()
