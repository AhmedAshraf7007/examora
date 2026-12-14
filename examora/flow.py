"""
flow.py
=======
Decision logic for ONE verification run (pre-exam or scheduled). Pure Python:
no camera, no models, no threads, so every branch is unit-tested.

Acceptance rule (both run kinds)
--------------------------------
A run PASSES only if passive PAD returned LIVE for every PAD check in the run,
the required head-turn challenge passed, and ArcFace matched. Specifically:

  * PAD SPOOF (any check)                     -> FAILED   (attempt rejected)
  * PAD UNCERTAIN / UNAVAILABLE / model error -> never PASSED
  * a passed head-turn challenge NEVER overrides a PAD result; it is an
    additional requirement, not a substitute
  * ArcFace is identity evidence only; it runs last and never counts as liveness

First validation (PRE_EXAM)
---------------------------
    PASSIVE_LIVENESS  LIVE -> continue | SPOOF -> FAILED | other -> INCONCLUSIVE
    CHALLENGE         random LEFT/RIGHT head turn (mandatory)
                      passed -> continue | failed twice -> FAILED | unavailable -> INCONCLUSIVE
    POST_CHALLENGE_LIVENESS (frames captured AFTER the movement)
                      LIVE -> continue | SPOOF -> FAILED | other -> INCONCLUSIVE
    IDENTITY          ArcFace on a frame captured AFTER the movement
                      MATCH -> PASSED | confirmed MISMATCH -> FAILED | error -> INCONCLUSIVE

Scheduled check (PERIODIC)
--------------------------
    PASSIVE_LIVENESS  LIVE -> IDENTITY | SPOOF -> FAILED | UNAVAILABLE -> INCONCLUSIVE
                      UNCERTAIN -> conditional CHALLENGE -> POST_CHALLENGE_LIVENESS
                      (must be LIVE) -> IDENTITY

Results
-------
  PASSED        all required checks passed
  FAILED        positive evidence of a problem (PAD spoof, failed challenge,
                confirmed mismatch). Needs human review; not an automatic verdict.
  INCONCLUSIVE  something was uncertain or could not be checked. Never a pass,
                never treated as misconduct.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .config import Settings
from .identity import IdentityOutcome, IdentityStatus
from .liveness import ChallengeStatus, LivenessResult, LivenessStatus

PRE_EXAM = "PRE_EXAM"
PERIODIC = "PERIODIC"


class Step(Enum):
    PASSIVE_LIVENESS = "PASSIVE_LIVENESS"
    CHALLENGE = "CHALLENGE"
    POST_CHALLENGE_LIVENESS = "POST_CHALLENGE_LIVENESS"
    IDENTITY = "IDENTITY"
    DONE = "DONE"


class RunResult(Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class RunOutcome:
    kind: str
    result: RunResult
    liveness: str
    identity: Optional[IdentityStatus]
    challenge_attempts: int
    challenge_passed: bool = False
    reasons: List[str] = field(default_factory=list)

    def summary(self) -> str:
        identity = self.identity.value if self.identity else "NOT_CHECKED"
        text = (f"{self.kind} {self.result.value}: liveness={self.liveness}, "
                f"challenge={'PASSED' if self.challenge_passed else 'NOT_PASSED'}"
                f" ({self.challenge_attempts} attempt(s)), identity={identity}")
        return f"{text}; {'; '.join(self.reasons)}" if self.reasons else text


class VerificationRun:
    def __init__(self, kind: str, settings: Settings, pad_available: bool,
                 challenge_available: bool, started_at: float):
        if kind not in (PRE_EXAM, PERIODIC):
            raise ValueError(f"invalid run kind {kind!r}")
        self.kind = kind
        self.settings = settings
        self.started_at = started_at
        self.fresh_after = started_at       # every frame used must be captured after this
        self.challenge_available = challenge_available
        self.liveness = "NOT_CHECKED"
        self.pad_results: List[LivenessStatus] = []   # every PAD verdict in this run
        self.challenge_required = kind == PRE_EXAM and settings.pre_exam_challenge_required
        self.challenge_attempts = 0
        self.challenge_passed = False
        self.identity: Optional[IdentityStatus] = None
        self.reasons: List[str] = []
        self.outcome: Optional[RunOutcome] = None
        self.step = Step.PASSIVE_LIVENESS
        if not pad_available:
            self.liveness = "UNAVAILABLE"
            self._finish(RunResult.INCONCLUSIVE, "passive PAD model unavailable; "
                                                 "no check can pass without it")
        elif self.challenge_required and not challenge_available:
            self._finish(RunResult.INCONCLUSIVE, "mandatory head-turn challenge unavailable "
                                                 "(no facial landmarks)")

    # ------------------------------------------------------------------ helpers
    @property
    def done(self) -> bool:
        return self.step is Step.DONE

    @property
    def initial_pad(self) -> Optional[LivenessStatus]:
        return self.pad_results[0] if self.pad_results else None

    @property
    def challenge_reason(self) -> str:
        if self.challenge_required:
            return "mandatory first-validation challenge"
        pad = self.initial_pad.value if self.initial_pad else "UNAVAILABLE"
        return f"conditional challenge: passive PAD was {pad}"

    @property
    def liveness_ok(self) -> bool:
        """
        PRE_EXAM: every PAD check LIVE and the mandatory challenge passed.
        PERIODIC: the latest PAD check LIVE (a conditional challenge after UNCERTAIN
        must be followed by a fresh LIVE result) and no SPOOF at any point.
        The challenge on its own never makes this True.
        """
        live = LivenessStatus.LIVE
        if not self.pad_results or self.pad_results[-1] is not live:
            return False
        if LivenessStatus.SPOOF in self.pad_results or LivenessStatus.UNAVAILABLE in self.pad_results:
            return False
        if self.kind == PRE_EXAM and any(r is not live for r in self.pad_results):
            return False
        if self.challenge_required and not self.challenge_passed:
            return False
        return self.challenge_attempts == 0 or self.challenge_passed

    def _finish(self, result: RunResult, reason: str = "") -> Step:
        if reason:
            self.reasons.append(reason)
        self.step = Step.DONE
        self.outcome = RunOutcome(self.kind, result, self.liveness, self.identity,
                                  self.challenge_attempts, self.challenge_passed,
                                  list(self.reasons))
        return self.step

    def abort(self, reason: str) -> Step:
        """Stop the run as INCONCLUSIVE (second face, face continuity lost, ...)."""
        if self.done:
            return self.step
        return self._finish(RunResult.INCONCLUSIVE, reason)

    # ------------------------------------------------------------- transitions
    def on_liveness(self, result: LivenessResult, now: float) -> Step:
        if self.step not in (Step.PASSIVE_LIVENESS, Step.POST_CHALLENGE_LIVENESS):
            raise RuntimeError(f"liveness result not expected in step {self.step.value}")
        post = self.step is Step.POST_CHALLENGE_LIVENESS
        stage = "post-challenge PAD" if post else "passive PAD"
        self.pad_results.append(result.status)

        if result.status is LivenessStatus.SPOOF:
            self.liveness = "SPOOF_AFTER_CHALLENGE" if post else "SPOOF"
            return self._finish(RunResult.FAILED, f"{stage} detected a presentation attack")
        if result.status is LivenessStatus.UNAVAILABLE:
            self.liveness = "UNAVAILABLE"
            return self._finish(RunResult.INCONCLUSIVE, f"{stage} unavailable: {result.detail}")
        if result.status is LivenessStatus.UNCERTAIN:
            self.liveness = "UNCERTAIN_AFTER_CHALLENGE" if post else "UNCERTAIN"
            conditional = (not post and self.kind == PERIODIC and self.challenge_available
                           and self.settings.challenge_on_suspicion_during_exam)
            if conditional:
                self.step = Step.CHALLENGE      # extra evidence; PAD must still become LIVE
                return self.step
            return self._finish(RunResult.INCONCLUSIVE, f"{stage} uncertain; a LIVE result "
                                                        "is required")

        # LIVE
        if post:
            first = self.pad_results[0]
            self.liveness = ("LIVE+CHALLENGE" if first is LivenessStatus.LIVE
                             else f"LIVE+CHALLENGE(initial {first.value})")
        else:
            self.liveness = "LIVE"
        if not post and self.challenge_required:
            self.step = Step.CHALLENGE
        else:
            self.step = Step.IDENTITY
        return self.step

    def on_challenge(self, status: ChallengeStatus, detail: str, now: float) -> Step:
        if self.step is not Step.CHALLENGE:
            raise RuntimeError(f"challenge result not expected in step {self.step.value}")
        self.challenge_attempts += 1
        if status is ChallengeStatus.PASSED:
            self.challenge_passed = True
            self.fresh_after = now        # later frames must be captured AFTER the movement
            self.step = Step.POST_CHALLENGE_LIVENESS   # PAD must confirm LIVE again
        elif status is ChallengeStatus.FAILED:
            if self.challenge_attempts < self.settings.challenge_max_attempts:
                self.step = Step.CHALLENGE  # caller starts a new attempt (new direction)
            else:
                self.liveness = "CHALLENGE_FAILED"
                return self._finish(RunResult.FAILED, f"head-turn challenge failed: {detail}")
        else:  # UNAVAILABLE
            return self._finish(RunResult.INCONCLUSIVE, f"challenge unavailable: {detail}")
        return self.step

    def on_identity(self, outcome: IdentityOutcome) -> Step:
        if self.step is not Step.IDENTITY:
            raise RuntimeError(f"identity result not expected in step {self.step.value}")
        self.identity = outcome.status
        if outcome.status is IdentityStatus.MISMATCH:
            return self._finish(RunResult.FAILED, "identity mismatch confirmed with fresh frames")
        if outcome.status is IdentityStatus.ERROR:
            return self._finish(RunResult.INCONCLUSIVE, f"identity check error: {outcome.reason}")
        # Identity matched. This is NOT liveness evidence: liveness must already be OK.
        if not self.liveness_ok:   # defensive; the transitions above should make this impossible
            return self._finish(RunResult.INCONCLUSIVE, "identity matched but liveness "
                                                        "requirements not met")
        return self._finish(RunResult.PASSED)
