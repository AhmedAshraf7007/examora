"""
multiple_faces.py
=================
Module C - continuous face-count monitoring during the exam. Moved unchanged
from ExamSession when the modules were separated.

The faces are found on every frame by the existing fast detector
(detection.FaceDetector: YuNet, Haar fallback) in the camera loop; this module
turns the face count into incidents, logged once per state change:

  * more than one face for `multiple_face_grace_seconds` (3 s) -> MULTIPLE_FACES,
    then MULTIPLE_FACES_CLEARED (with duration and max faces seen)
  * no face for `no_face_grace_seconds` (5 s) -> FACE_MISSING, then FACE_DETECTED
    (same mechanism, so it lives here too)

  * more than one face CONTINUOUSLY for `multiple_face_terminate_seconds` (10 s)
    -> EXAM_TERMINATED: `termination_reason` is set and the session ends the exam

Detector flicker shorter than `clear_tolerance_seconds` is ignored. The other
incidents are for a proctor to review.
"""

from typing import Optional, Tuple

from ..conditions import ALERT, WARN, PersistentCondition
from ..config import Settings
from ..events import EventType
from ..verification_runner import LogFunction


class MultipleFaceMonitor:
    def __init__(self, settings: Settings, log: LogFunction):
        self.settings = settings
        self._log = log
        self.no_face = PersistentCondition(settings.no_face_grace_seconds,
                                           settings.clear_tolerance_seconds)
        self.multi_face = PersistentCondition(settings.multiple_face_grace_seconds,
                                              settings.clear_tolerance_seconds)
        self.multi_face_max = 0
        self.terminate = None
        if settings.multiple_face_terminate_seconds is not None:
            self.terminate = PersistentCondition(settings.multiple_face_terminate_seconds,
                                                 settings.clear_tolerance_seconds)
        self.termination_reason = ""

    def start(self) -> None:
        self.no_face.reset()
        self.multi_face.reset()
        self.multi_face_max = 0
        if self.terminate is not None:
            self.terminate.reset()
        self.termination_reason = ""

    def update(self, now: float, face_count: int) -> None:
        event = self.no_face.update(face_count == 0, now)
        if event == "opened":
            self._log(EventType.FACE_MISSING,
                      f"no face detected for at least {self.settings.no_face_grace_seconds:.0f}s")
        elif event == "closed":
            self._log(EventType.FACE_DETECTED,
                      f"face returned after about {self.no_face.last_duration:.1f}s")

        if face_count > 1:
            self.multi_face_max = max(self.multi_face_max, face_count)
        event = self.multi_face.update(face_count > 1, now)
        if event == "opened":
            self._log(EventType.MULTIPLE_FACES,
                      f"{face_count} faces visible for at least "
                      f"{self.settings.multiple_face_grace_seconds:.0f}s")
        elif event == "closed":
            self._log(EventType.MULTIPLE_FACES_CLEARED,
                      f"back to one face after about {self.multi_face.last_duration:.1f}s "
                      f"(max faces seen: {self.multi_face_max})")
        if (self.terminate is not None and not self.termination_reason
                and self.terminate.update(face_count > 1, now) == "opened"):
            self.termination_reason = (
                f"more than one face visible for {self.settings.multiple_face_terminate_seconds:.0f}"
                f" continuous seconds (max faces seen: {self.multi_face_max})")
            self._log(EventType.EXAM_TERMINATED, self.termination_reason, "MULTIPLE_FACES")
        if not self.multi_face.active and face_count <= 1:
            self.multi_face_max = 0

    def main_status(self, now: float) -> Optional[Tuple[str, str]]:
        if self.no_face.incident_open:
            return "NO FACE DETECTED - INCIDENT RECORDED", ALERT
        if self.no_face.active:
            return (f"NO FACE DETECTED ({self.no_face.elapsed(now):.0f}s / "
                    f"{self.settings.no_face_grace_seconds:.0f}s)"), WARN
        if self.multi_face.incident_open:
            return "MULTIPLE FACES - INCIDENT RECORDED", ALERT
        if self.multi_face.active:
            return (f"MULTIPLE FACES ({self.multi_face.elapsed(now):.0f}s / "
                    f"{self.settings.multiple_face_grace_seconds:.0f}s)"), WARN
        return None
