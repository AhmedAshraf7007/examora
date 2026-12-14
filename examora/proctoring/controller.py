"""
controller.py
=============
The central controller of the during-exam proctoring modules:

  B  PeriodicValidation   random identity check in every 5-minute interval
  C  MultipleFaceMonitor  face-count incidents (multiple faces, no face)
  D  PhoneMonitor         YOLO11 phone detection        (own thread, optional)
  E  GazeMonitor          MediaPipe eye tracking        (own thread, optional)

Responsibilities: start the model threads (they load in the background while
the pre-exam stage runs), start monitoring when the exam starts, distribute the
camera frames, pass results to the modules, collect their warning banners, and
close open incidents / stop threads / release models when the exam ends.

All modules log through the same EventLogger (the existing violation system):
one INCIDENT row per confirmed violation, never a termination. A module whose
model cannot load is disabled alone; the others keep running.

The pre-exam verification (Module A) is a separate stage, see monitor.py.
"""

import random
import threading
from typing import List, Optional, Tuple

from ..conditions import INFO, OK
from ..config import Settings
from ..events import EventType
from ..flow import Step
from ..verification_runner import LogFunction, VerificationRunner
from .eye_tracking import GazeMonitor
from .frames import LatestFrame
from .multiple_faces import MultipleFaceMonitor
from .periodic_validation import PeriodicValidation
from .phone_detection import PhoneMonitor


class ProctoringController:
    def __init__(self, settings: Settings, log: LogFunction,
                 runner: Optional[VerificationRunner], rng: random.Random,
                 stop_event: Optional[threading.Event] = None,
                 phone: Optional[PhoneMonitor] = None, gaze: Optional[GazeMonitor] = None,
                 frames: Optional[LatestFrame] = None):
        """
        With a `stop_event`, the phone / gaze modules enabled in `settings` are created
        here and share one LatestFrame; without it (unit tests), only B and C exist
        unless modules are passed in explicitly.
        """
        self.settings = settings
        self._log = log
        self.runner = runner
        self.periodic = PeriodicValidation(settings, log, runner, rng)
        self.faces = MultipleFaceMonitor(settings, log)
        self.frames = frames
        if stop_event is not None:
            self.frames = self.frames or LatestFrame()
            if phone is None and settings.phone_detection_enabled:
                phone = PhoneMonitor(settings, log, self.frames, stop_event)
            if gaze is None and settings.gaze_tracking_enabled:
                gaze = GazeMonitor(settings, log, self.frames, stop_event)
        self.phone = phone
        self.gaze = gaze
        self._ready_logged = False

    @property
    def termination_reason(self) -> str:
        """Non-empty once a rule has ended the exam (multiple faces for 10 s)."""
        return self.faces.termination_reason

    @property
    def model_monitors(self) -> List[Tuple[str, object]]:
        """(label, module) for the optional model-based modules, present or not."""
        return [(PhoneMonitor.LABEL, self.phone), (GazeMonitor.LABEL, self.gaze)]

    @property
    def threads(self):
        return [m.thread for _, m in self.model_monitors if m is not None]

    # -------------------------------------------------------------- lifecycle
    def start_threads(self) -> None:
        """Start loading the phone / gaze models in the background."""
        for thread in self.threads:
            thread.start()

    def begin_exam(self, now: float) -> None:
        """The exam starts: reset the face rules and draw the first random check."""
        self.faces.start()
        self.periodic.start(now)
        self._log(EventType.MONITORING_STARTED,
                  f"identity verification once at a random moment in every "
                  f"{self.settings.identity_check_interval:.0f}s interval")

    def stop(self, timeout: float = 2.0) -> None:
        """
        Exam ended: close open incidents (with their durations), then wait for the
        threads (the caller sets the stop event first) and release the models.
        """
        for _, module in self.model_monitors:
            if module is not None:
                module.shutdown()
        if self.frames is not None:
            self.frames.wanted = False
        for thread in self.threads:
            if thread.ident is not None:          # started
                thread.join(timeout)
            close = getattr(thread.model, "close", None)
            if close is not None and not thread.is_alive():
                close()

    # -------------------------------------------------------------- per frame
    def distribute(self, frame, now: float) -> None:
        """Hand the camera frame to the model threads (copied only while one is active)."""
        if self.frames is not None:
            self.frames.put(frame, now)

    def update(self, now: float, analysis) -> None:
        """During the exam: face-count rule, then the running check or the schedule."""
        self.faces.update(now, analysis.face_count)
        if self.runner.run is not None:
            self.runner.advance(now, analysis)
        else:
            self.periodic.update(now, analysis)

    def update_models(self, now: float, monitoring: bool, challenge_active: bool,
                      verification_status: str) -> None:
        """Activate / pause the model modules and process their results (every frame)."""
        self._log_readiness()
        if self.phone is not None:
            self.phone.set_active(monitoring)
        if self.gaze is not None:
            self.gaze.set_active(monitoring and not challenge_active)
        if self.frames is not None:
            self.frames.wanted = any(m.active for _, m in self.model_monitors if m is not None)
        if self.phone is not None:
            self.phone.process(verification_status)
        if self.gaze is not None:
            self.gaze.process()

    def _log_readiness(self) -> None:
        threads = self.threads
        if self._ready_logged or not all(t.loaded.is_set() for t in threads):
            return
        self._ready_logged = True
        parts = []
        for label, module in self.model_monitors:
            if module is None:
                parts.append(f"{label} DISABLED")
                continue
            model = module.thread.model
            parts.append(f"{label} {model.state}"
                         f"{f' ({model.MODEL_DESCRIPTION})' if model.available else ''}")
            if not model.available:
                self._log(EventType.MODEL_INIT_FAILED,
                          f"{label} unavailable, exam continues without it: {model.error}",
                          "UNAVAILABLE")
        if threads:
            self._log(EventType.BEHAVIOUR_MODELS_READY, "; ".join(parts))

    # ---------------------------------------------------------------------- UI
    def main_status(self, now: float) -> Tuple[str, str]:
        run = self.runner.run
        if run is not None and run.step is Step.CHALLENGE:
            return "LIVENESS CHALLENGE - FOLLOW THE INSTRUCTION", INFO
        return self.faces.main_status(now) or ("EXAM IN PROGRESS - MONITORING ACTIVE", OK)

    def alerts(self, now: float) -> List[str]:
        """Warning banners for the preview: only for CONFIRMED behaviour."""
        lines = [m.alert(now) for _, m in self.model_monitors if m is not None]
        return [line for line in lines if line]

    def debug_text(self) -> str:
        return " ".join(m.debug_text() for _, m in self.model_monitors if m is not None)
