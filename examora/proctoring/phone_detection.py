"""
phone_detection.py
==================
Module D - mobile phone detection during the exam. Moved unchanged from
behaviour.py when the modules were separated.

The detector and its decision logic are in phone.py (YOLO11 ONNX model,
preprocessing, thresholds, multi-frame confirmation, cooldown). This module
runs the detector on its own background thread over the shared frames and
turns the tracker's events into log rows:

  * "opened" -> PHONE_DETECTED (INCIDENT): confidence, box, verification status
  * "hidden" / "resumed" -> not logged: one continuous event = one warning
  * "closed" -> PHONE_CLEARED (INFO): total duration, detections, confidence
"""

import threading
from typing import Optional

from ..config import Settings
from ..events import EventType
from ..phone import PhoneDetector, PhoneTracker
from ..verification_runner import LogFunction
from .frames import AnalyserThread, LatestFrame


class PhoneMonitor:
    LABEL = "phone detection"

    def __init__(self, settings: Settings, log: LogFunction, frames: LatestFrame,
                 stop_event: threading.Event, model=None):
        self.settings = settings
        self._log = log
        self.thread = AnalyserThread("PhoneDetection", model or PhoneDetector(settings), frames,
                                     settings.phone_interval_seconds, stop_event)
        self.tracker = PhoneTracker(settings)
        self.active = False
        self.incidents = 0
        self.verification_status = ""

    def set_active(self, active: bool) -> None:
        thread = self.thread
        active = active and thread.model.available
        if active == self.active:
            return
        self.active = active
        if active:
            self.tracker.reset()
            thread.active.set()
        else:
            thread.active.clear()
            self._close("monitoring paused")

    def process(self, verification_status: str) -> None:
        """Handle every detection the thread produced since the last frame."""
        self.verification_status = verification_status
        for stamp, detections in self.thread.drain():
            if self.active:
                self._on_detections(stamp, detections)

    def _on_detections(self, now: float, detections) -> None:
        # "hidden" (banner off) and "resumed" (same event again) are deliberately not
        # logged: one continuous event = one PHONE_DETECTED incident, one warning.
        event = self.tracker.update(now, detections)
        if event == "opened":
            self.incidents += 1
            x, y, w, h = self.tracker.last_box
            self._log(EventType.PHONE_DETECTED,
                      f"Mobile Phone Detected: confirmed in {self.tracker.confirmed_hits}/"
                      f"{self.settings.phone_confirm_window} detections at the same place; "
                      f"confidence {self.tracker.peak_confidence:.2f}; box x={x} y={y} w={w} h={h}; "
                      f"verification status: {self.verification_status or 'n/a'}; "
                      f"incident #{self.incidents}",
                      "PHONE", self.tracker.peak_confidence)
        elif event == "closed":
            self._log_cleared(f"no phone for {self.settings.phone_cooldown_seconds:.0f}s")

    def _log_cleared(self, reason: str) -> None:
        p = self.tracker
        merged = f"; {p.reappearances} re-appearance(s) merged" if p.reappearances else ""
        self._log(EventType.PHONE_CLEARED,
                  f"Mobile Phone Detected event #{self.incidents} ended: duration "
                  f"{p.duration:.1f}s, {p.frames_seen} detections, confidence peak "
                  f"{p.peak_confidence:.2f} / mean {p.mean_confidence:.2f}{merged}; "
                  f"verification status: {self.verification_status or 'n/a'}; {reason}",
                  "CLEARED", p.duration)

    def _close(self, reason: str) -> None:
        if self.tracker.event_open:
            self._log_cleared(reason)
        self.tracker.reset()

    def shutdown(self) -> None:
        """Close an open event (with its duration) before SESSION_ENDED."""
        if self.tracker.event_open:
            self._log_cleared("session ended")
        self.tracker.reset()

    # ------------------------------------------------------------------ UI
    def alert(self, now: float) -> Optional[str]:
        if self.tracker.warning_active:
            return "MOBILE PHONE DETECTED - PUT IT AWAY - INCIDENT RECORDED"
        return None

    def debug_text(self) -> str:
        return f"phone={self.tracker.state}/{self.thread.inference_ms:.0f}ms"
