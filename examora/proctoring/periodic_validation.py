"""
periodic_validation.py
======================
Module B - identity validation DURING the exam. Moved unchanged from
ExamSession when the modules were separated; independent of the pre-exam module.

* One validation at a random, undisclosed moment in every interval of
  `identity_check_interval` seconds (5 minutes), drawn by schedule.py.
* At that moment: wait up to `verification_face_wait_seconds` for one clear
  face, then a PERIODIC run on the shared VerificationRunner (passive PAD, a
  conditional challenge only if PAD is UNCERTAIN, then ArcFace).
* Mismatch / spoof -> one confirmation run -> REVIEW_REQUIRED (a series of
  failed intervals is flagged once). No face -> retries -> VERIFICATION_MISSED.
  The exam is never ended by this module.
"""

import random
from typing import Optional

from ..config import Settings
from ..events import EventType
from ..flow import PERIODIC, RunOutcome, RunResult, VerificationRun
from ..schedule import (CONFIRM, CONFIRMED_FAILURE, MISSED, UNCONFIRMED_FAILURE, SlotStatus,
                        VerificationSchedule, format_clock)
from ..verification_runner import LogFunction, VerificationRunner


class PeriodicValidation:
    def __init__(self, settings: Settings, log: LogFunction, runner: Optional[VerificationRunner],
                 rng: random.Random):
        self.settings = settings
        self._log = log
        self.runner = runner
        self.rng = rng
        self.schedule: Optional[VerificationSchedule] = None
        self.face_wait_since: Optional[float] = None
        self.last_periodic_result: Optional[RunResult] = None

    def start(self, now: float) -> None:
        # The exam clock starts now (monotonic). The random moments are drawn inside the
        # schedule and are never logged before they happen.
        self.schedule = VerificationSchedule(self.settings, now, self.rng)
        self.face_wait_since = None

    def update(self, now: float, analysis) -> None:
        """Called on every exam frame while no run is active."""
        schedule = self.schedule
        if schedule is None or not schedule.due(now) or self.runner.worker.busy:
            return
        if analysis.usable:
            self.face_wait_since = None
            attempt = (f", {schedule.interval_label()} attempt "
                       f"{schedule.slot.attempts + 1}/{schedule.max_attempts}"
                       f"{' (confirmation run)' if schedule.awaiting_confirmation else ''}")
            self.runner.start(PERIODIC, now, analysis, attempt, self._on_complete)
            return
        # Case "no face": wait briefly for a clear single face, then count the attempt
        # and retry after a short delay (never terminate on one bad frame).
        if self.face_wait_since is None:
            self.face_wait_since = now
        waited = now - self.face_wait_since
        if waited < self.settings.verification_face_wait_seconds:
            return
        self.face_wait_since = None
        reason = {0: "no face", 1: "image not clear enough"}.get(analysis.face_count,
                                                                 "more than one face")
        self._log(EventType.VERIFICATION_DELAYED,
                  f"{schedule.interval_label()} attempt {schedule.slot.attempts + 1}/"
                  f"{schedule.max_attempts}: {reason} for {waited:.0f}s", "INCONCLUSIVE")
        self._scheduled_result(now, RunResult.INCONCLUSIVE, f"{reason} at verification time")

    def _on_complete(self, run: VerificationRun, outcome: RunOutcome, now: float) -> None:
        # Scheduled check during the exam: never terminate, only retry / confirm / flag.
        self._scheduled_result(now, outcome.result, outcome.summary())

    def _scheduled_result(self, now: float, result: RunResult, summary: str) -> None:
        schedule = self.schedule
        slot = schedule.slot
        pending = slot.pending_failure
        action = schedule.record(now, result, summary)
        if action == CONFIRM:
            return                                   # confirmation run follows shortly
        if action in (CONFIRMED_FAILURE, UNCONFIRMED_FAILURE):
            why = ("confirmed by a second run" if action == CONFIRMED_FAILURE and pending
                   else "confirmation run not possible" if action == UNCONFIRMED_FAILURE
                   else "confirmation run disabled")
            if self.last_periodic_result is not RunResult.FAILED:   # flag a series once
                self._log(EventType.REVIEW_REQUIRED,
                          f"{schedule.interval_label(slot)}: {why}; {summary}"
                          f"{f' | first run: {pending}' if pending and pending != summary else ''}",
                          "FAILED")
            self.last_periodic_result = RunResult.FAILED
        elif action == MISSED:
            self._log(EventType.VERIFICATION_MISSED,
                      f"{schedule.interval_label(slot)}: no conclusive identity verification "
                      f"after {slot.attempts} attempt(s) ({', '.join(slot.results)}); {summary}",
                      "MISSED")
            self.last_periodic_result = RunResult.INCONCLUSIVE
        elif slot.status is SlotStatus.PASSED:
            self.last_periodic_result = RunResult.PASSED
        if slot.status is not SlotStatus.PENDING:
            # Only now, after the fact, is the random moment of this interval logged.
            self._log(EventType.VERIFICATION_COMPLETED,
                      f"{schedule.interval_label(slot)} done: {slot.status.value} at random "
                      f"time {format_clock(slot.offset(schedule.exam_start))} after "
                      f"{slot.attempts} attempt(s) ({', '.join(slot.results)})",
                      slot.status.value)
        for skipped in schedule.skipped:
            self._log(EventType.VERIFICATION_MISSED,
                      f"{schedule.interval_label(skipped)}: interval passed while an earlier "
                      "verification was still being retried", "MISSED")
