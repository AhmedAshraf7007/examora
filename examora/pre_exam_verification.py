"""
pre_exam_verification.py
========================
Module A - identity verification BEFORE the exam starts (the exam gate).
Moved unchanged from ExamSession when the modules were separated; it knows
nothing about the during-exam proctoring modules.

* Waits for one clear, usable face for `initial_stable_seconds`, then starts a
  PRE_EXAM run on the shared VerificationRunner: passive PAD -> mandatory random
  head-turn challenge -> PAD on fresh frames -> ArcFace against the registered photo.
* PASSED  -> EXAM_START_APPROVED, then `on_passed(now)`: the exam may start.
* Not passed -> EXAM_START_BLOCKED, retry after `pre_exam_retry_cooldown`.
  After `max_pre_exam_attempts`: `on_blocked()` and REVIEW_REQUIRED; only a
  proctor reset allows new attempts.
"""

from typing import Callable, Optional, Tuple

from .conditions import INFO, WARN, ALERT
from .config import Settings
from .detection import ISSUE_MESSAGES
from .events import EventType
from .flow import PRE_EXAM, RunOutcome, RunResult, Step, VerificationRun
from .verification_runner import LogFunction, VerificationRunner


class PreExamVerification:
    def __init__(self, settings: Settings, log: LogFunction, runner: VerificationRunner,
                 on_passed: Callable[[float], None], on_blocked: Callable[[], None]):
        self.settings = settings
        self._log = log
        self.runner = runner
        self.on_passed = on_passed
        self.on_blocked = on_blocked
        self.attempts = 0
        self.usable_since: Optional[float] = None
        self.next_attempt_at = 0.0

    def begin(self, now: float) -> None:
        """Models are ready: the first attempt may start as soon as the face is stable."""
        self.next_attempt_at = now

    def update(self, now: float, analysis) -> None:
        """Called on every frame while no run is active."""
        if analysis.usable:
            if self.usable_since is None:
                self.usable_since = now
        else:
            self.usable_since = None
        if (self.usable_since is not None
                and now - self.usable_since >= self.settings.initial_stable_seconds
                and now >= self.next_attempt_at
                and not self.runner.worker.busy):
            attempt = f", attempt {self.attempts + 1}/{self.settings.max_pre_exam_attempts}"
            self.runner.start(PRE_EXAM, now, analysis, attempt, self._on_complete)

    def _on_complete(self, run: VerificationRun, outcome: RunOutcome, now: float) -> None:
        if outcome.result is RunResult.PASSED:
            self._log(EventType.EXAM_START_APPROVED, outcome.summary(), "PASSED")
            self.on_passed(now)
            return
        self.attempts += 1
        self._log(EventType.EXAM_START_BLOCKED,
                  f"attempt {self.attempts}/{self.settings.max_pre_exam_attempts}: "
                  f"{'; '.join(outcome.reasons) or outcome.result.value}",
                  outcome.result.value)
        self.usable_since = None
        if self.attempts >= self.settings.max_pre_exam_attempts:
            self.on_blocked()
            self._log(EventType.REVIEW_REQUIRED,
                      "pre-exam verification did not pass; proctor review required",
                      outcome.result.value)
        else:
            self.next_attempt_at = now + self.settings.pre_exam_retry_cooldown

    def proctor_reset(self, now: float) -> None:
        """Allow new attempts after a proctor has reviewed a BLOCKED session."""
        self.attempts = 0
        self.usable_since = None
        self.next_attempt_at = now
        self._log(EventType.PROCTOR_RESET, "pre-exam attempts reset after proctor review")

    # ------------------------------------------------------------------ UI
    def main_status(self, now: float, analysis) -> Tuple[str, str]:
        run = self.runner.run
        if run is not None:
            if run.step is Step.CHALLENGE:
                return "LIVENESS CHALLENGE - FOLLOW THE INSTRUCTION", INFO
            return "VERIFYING... PLEASE FACE THE CAMERA AND HOLD STILL", INFO
        if analysis.face_count == 0:
            return "NO FACE DETECTED - PLEASE FACE THE CAMERA", WARN
        if analysis.face_count > 1:
            return "MULTIPLE FACES - ONLY THE STUDENT MAY BE VISIBLE", ALERT
        if analysis.issue:
            return ISSUE_MESSAGES.get(analysis.issue, "IMAGE QUALITY TOO LOW"), WARN
        if now < self.next_attempt_at:
            return "RETRYING SHORTLY - KEEP FACING THE CAMERA", WARN
        return "HOLD STILL - PREPARING VERIFICATION", WARN

    def attempt_text(self) -> str:
        return (f"Attempt {min(self.attempts + 1, self.settings.max_pre_exam_attempts)}"
                f"/{self.settings.max_pre_exam_attempts}")
