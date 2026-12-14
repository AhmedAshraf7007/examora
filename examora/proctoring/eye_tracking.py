"""
eye_tracking.py
===============
Module E - eye tracking during the exam. Moved unchanged from behaviour.py
when the modules were separated.

The estimator and its decision logic are in gaze.py (MediaPipe Face Landmarker,
per-student baseline, direction classification, blink handling, duration
thresholds). This module runs the estimator on its own background thread over
the shared frames and turns the tracker's events into log rows:

  * first seconds of the exam -> GAZE_CALIBRATED (the student's own baseline)
  * looking away longer than the limit -> GAZE_AWAY (INCIDENT): direction, duration
  * looking back -> GAZE_RETURNED (INFO): total duration

It is paused during a head-turn challenge (the student is told to look away then).
"""

import threading
from typing import Optional

from ..config import Settings
from ..events import EventType
from ..gaze import GazeCalibrator, GazeEstimator, GazeTracker, classify_gaze
from ..verification_runner import LogFunction
from .frames import AnalyserThread, LatestFrame


class GazeMonitor:
    LABEL = "eye tracking"

    def __init__(self, settings: Settings, log: LogFunction, frames: LatestFrame,
                 stop_event: threading.Event, model=None):
        self.settings = settings
        self._log = log
        self.thread = AnalyserThread("EyeTracking", model or GazeEstimator(settings), frames,
                                     settings.gaze_interval_seconds, stop_event)
        self.tracker = GazeTracker(settings)
        self.calibrator = GazeCalibrator(settings)
        self.baseline = None
        self.last_direction = ""
        self.active = False
        self.incidents = 0

    def set_active(self, active: bool) -> None:
        thread = self.thread
        active = active and thread.model.available
        if active == self.active:
            return
        self.active = active
        if active:
            thread.active.set()
        else:
            thread.active.clear()
            self._close("eye tracking paused (head-turn challenge or end of monitoring)")
            self.tracker.reset()

    def process(self) -> None:
        """Handle every gaze sample the thread produced since the last frame."""
        for stamp, features in self.thread.drain():
            if self.active:
                self._on_features(stamp, features)

    def _on_features(self, now: float, features) -> None:
        if self.baseline is None:
            self.baseline = self.calibrator.add(now, features)
            if self.baseline is not None:
                self._log(EventType.GAZE_CALIBRATED,
                          f"looking-at-screen baseline from {len(self.calibrator.samples)} "
                          f"samples: {self.baseline.describe()}", "CALIBRATED")
            return
        self.last_direction = classify_gaze(features, self.baseline, self.settings)
        event = self.tracker.update(now, self.last_direction)
        if event == "opened":
            self.incidents += 1
            direction = self.tracker.direction
            self._log(EventType.GAZE_AWAY,
                      f"looking {direction} continuously for {self.tracker.elapsed(now):.1f}s "
                      f"(limit {self.tracker.thresholds[direction]:.0f}s; "
                      f"{self.tracker.breakdown()}); incident #{self.incidents}",
                      direction, self.tracker.elapsed(now))
        elif event == "closed":
            self._log_returned("looked back at the screen")

    def _log_returned(self, reason: str) -> None:
        g = self.tracker
        self._log(EventType.GAZE_RETURNED,
                  f"looked {g.last_direction or g.direction} for "
                  f"{g.last_duration:.1f}s in total ({g.breakdown()}); {reason}",
                  g.last_direction or g.direction, g.last_duration)

    def _close(self, reason: str) -> None:
        g = self.tracker
        if g.incident_open:
            g.last_duration = (g.last_off or g.start) - g.start
            g.last_direction = g.direction
            self._log_returned(reason)

    def shutdown(self) -> None:
        """Close an open incident (with its duration) before SESSION_ENDED."""
        self._close("session ended")
        self.tracker.reset()

    # ------------------------------------------------------------------ UI
    def alert(self, now: float) -> Optional[str]:
        g = self.tracker
        if not g.incident_open:
            return None
        direction = g.direction
        where = "AWAY FROM" if direction == "AWAY" else f"{direction} OF"
        return f"LOOKING {where} THE SCREEN ({g.elapsed(now):.0f}s) - INCIDENT RECORDED"

    def debug_text(self) -> str:
        gaze = self.last_direction or ("CALIBRATING" if self.active else "-")
        return f"gaze={gaze}/{self.thread.inference_ms:.0f}ms"
