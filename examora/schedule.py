"""
schedule.py
===========
Unpredictable identity re-verification during the exam: exactly ONE scheduled
verification inside every interval of `identity_check_interval` seconds
(default 5 minutes), at a random moment, drawn independently per interval.

    exam start (t=0)       5:00                  10:00                 15:00
    |----- interval 1 -----|----- interval 2 -----|----- interval 3 -----|
          ^ 01:23                         ^ 09:55      ^ 12:10

* Interval k always covers [start + k*L, start + (k+1)*L). The start is the
  moment monitoring begins, measured with time.monotonic(): changing the
  Windows clock, pausing the preview or retrying a check cannot move it.
* The random moment is drawn with the operating system's random generator
  (random.SystemRandom) when the interval's slot is created. It is never shown
  or logged in advance; it is written to the log only after the interval's
  verification has finished.
* Retries never re-draw a later time: they happen a short, fixed delay after
  the failed attempt, inside the same slot, and the slot has a hard attempt limit.
* The next interval's moment is drawn independently of the previous one. If a
  slot overran into the next interval (retries), the next moment is re-drawn
  at random between "now + min gap" and the end of that interval, so it still
  happens once, still unpredictably, and never overlaps the previous check.

Per slot (pure decision logic; ExamSession does the logging):

    attempt result   PASSED        -> slot PASSED (a pending failure was not confirmed)
                     FAILED        -> first time: CONFIRM (one confirmation run after
                                      failed_recheck_seconds) | again: CONFIRMED_FAILURE
                     INCONCLUSIVE  -> RETRY after inconclusive_recheck_seconds, until
                     (no face, ...)   1 + verification_max_retries attempts were used:
                                      then MISSED (or UNCONFIRMED_FAILURE if a failure
                                      was waiting for its confirmation)
"""

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .config import Settings
from .flow import RunResult


class SlotStatus(Enum):
    PENDING = "PENDING"
    PASSED = "PASSED"
    FAILED = "FAILED"            # confirmed failure (or failure that could not be re-checked)
    MISSED = "MISSED"            # no conclusive verification possible in this interval


# Actions returned to ExamSession
PASSED, RETRY, CONFIRM = "PASSED", "RETRY", "CONFIRM"
CONFIRMED_FAILURE, UNCONFIRMED_FAILURE, MISSED = "CONFIRMED_FAILURE", "UNCONFIRMED_FAILURE", "MISSED"


@dataclass
class IntervalSlot:
    index: int                   # 0 = first interval
    start: float
    end: float
    scheduled_at: float          # the random moment (monotonic time)
    next_attempt_at: float
    attempts: int = 0
    pending_failure: str = ""    # summary of a FAILED attempt awaiting its confirmation
    status: SlotStatus = SlotStatus.PENDING
    results: List[str] = field(default_factory=list)

    def offset(self, exam_start: float) -> float:
        return self.scheduled_at - exam_start


def format_clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class VerificationSchedule:
    def __init__(self, settings: Settings, exam_start: float,
                 rng: Optional[random.Random] = None):
        self.settings = settings
        self.exam_start = exam_start
        self.rng = rng or random.SystemRandom()
        self.completed: List[IntervalSlot] = []
        self.skipped: List[IntervalSlot] = []     # intervals passed over by the last _finish
        self.slot = self._make_slot(0, not_before=exam_start)

    @property
    def length(self) -> float:
        return self.settings.identity_check_interval

    @property
    def max_attempts(self) -> int:
        return 1 + self.settings.verification_max_retries

    def interval_label(self, slot: Optional[IntervalSlot] = None) -> str:
        slot = slot or self.slot
        return (f"interval {slot.index + 1} ({format_clock(slot.start - self.exam_start)}-"
                f"{format_clock(slot.end - self.exam_start)})")

    def _make_slot(self, index: int, not_before: float) -> IntervalSlot:
        s = self.settings
        start = self.exam_start + index * self.length
        end = start + self.length
        low = max(start, not_before + s.verification_min_gap_seconds)
        high = end - s.verification_end_margin_seconds
        at = self.rng.uniform(low, high) if low < high else low
        return IntervalSlot(index, start, end, at, at)

    # ------------------------------------------------------------------------
    def due(self, now: float) -> bool:
        return self.slot.status is SlotStatus.PENDING and now >= self.slot.next_attempt_at

    @property
    def awaiting_confirmation(self) -> bool:
        return bool(self.slot.pending_failure)

    def record(self, now: float, result: RunResult, summary: str) -> str:
        """Result of one attempt of the current slot -> action (see module doc)."""
        s, slot = self.settings, self.slot
        slot.attempts += 1
        slot.results.append(result.value)
        if result is RunResult.PASSED:
            return self._finish(now, SlotStatus.PASSED, PASSED)
        if result is RunResult.FAILED:
            if s.mismatch_confirmation_run and not slot.pending_failure \
                    and slot.attempts < self.max_attempts:
                slot.pending_failure = summary
                slot.next_attempt_at = now + s.failed_recheck_seconds
                return CONFIRM
            return self._finish(now, SlotStatus.FAILED, CONFIRMED_FAILURE)
        if slot.attempts >= self.max_attempts:
            if slot.pending_failure:
                return self._finish(now, SlotStatus.FAILED, UNCONFIRMED_FAILURE)
            return self._finish(now, SlotStatus.MISSED, MISSED)
        slot.next_attempt_at = now + s.inconclusive_recheck_seconds
        return RETRY

    def _finish(self, now: float, status: SlotStatus, action: str) -> str:
        self.slot.status = status
        self.completed.append(self.slot)
        self.skipped = []
        index = self.slot.index + 1
        while self.exam_start + (index + 1) * self.length <= now:
            # The whole next interval already passed (the check overran by minutes):
            # it is recorded as missed, never silently skipped.
            skipped = IntervalSlot(index, self.exam_start + index * self.length,
                                   self.exam_start + (index + 1) * self.length, now, now,
                                   status=SlotStatus.MISSED, results=["NOT_RUN"])
            self.completed.append(skipped)
            self.skipped.append(skipped)
            index += 1
        self.slot = self._make_slot(index, not_before=now)
        return action
