"""
conditions.py
=============
Shared helpers used by more than one module: the semantic status levels of the
preview overlay and the time-persistent condition behind every grace period.
(Moved unchanged from monitor.py when the modules were separated.)
"""

from typing import Optional

# Semantic levels for status lines; the preview maps them to colours.
OK, INFO, WARN, ALERT, MUTED = "OK", "INFO", "WARN", "ALERT", "MUTED"


class PersistentCondition:
    """
    Tracks a True/False condition over time.

    * "opened" is returned ONCE when the condition has been continuously true
      for `required_seconds` -> log exactly one incident.
    * "closed" is returned once when an opened incident ends.
    * Short flicker (< clear_tolerance seconds of False) is ignored, so one
      unlucky frame cannot reset the timer or end an incident.
    """

    def __init__(self, required_seconds: float, clear_tolerance: float):
        self.required = required_seconds
        self.tolerance = clear_tolerance
        self.reset()

    def reset(self) -> None:
        self.start: Optional[float] = None
        self.last_true: Optional[float] = None
        self.incident_open = False
        self.last_duration = 0.0

    @property
    def active(self) -> bool:
        return self.start is not None

    def elapsed(self, now: float) -> float:
        return 0.0 if self.start is None else now - self.start

    def update(self, is_true: bool, now: float) -> Optional[str]:
        if is_true:
            self.last_true = now
            if self.start is None:
                self.start = now
            if not self.incident_open and now - self.start >= self.required:
                self.incident_open = True
                return "opened"
            return None
        if self.start is not None and now - self.last_true >= self.tolerance:
            was_open = self.incident_open
            self.last_duration = self.last_true - self.start
            self.start = None
            self.last_true = None
            self.incident_open = False
            return "closed" if was_open else None
        return None
