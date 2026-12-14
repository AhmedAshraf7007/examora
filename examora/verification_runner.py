"""
verification_runner.py
======================
The shared engine that drives ONE identity verification run, used by both
Module A (pre-exam verification) and Module B (periodic validation during the
exam). Moved unchanged from ExamSession when the modules were separated.

A run (flow.VerificationRun) is: passive PAD -> head-turn challenge (when
required) -> PAD on fresh frames -> ArcFace. The runner:

* submits the PAD / ArcFace jobs to the single VerificationWorker thread
  (one job at a time, never two runs at once),
* drives the head-turn challenge from the per-frame face landmarks,
* aborts the run on a second face or a broken face continuity (face swap),
* logs every step, and hands the finished RunOutcome to the module that
  started the run (`on_complete`), which decides what it means.
"""

import random
from typing import Callable, Optional, Tuple

from .conditions import PersistentCondition
from .config import Settings
from .events import EventType
from .flow import RunOutcome, Step, VerificationRun
from .identity import IdentityOutcome, IdentityStatus
from .liveness import (ChallengeStatus, HeadTurnChallenge, LivenessResult, LivenessStatus,
                       select_challenge_direction)
from .worker import IDENTITY_JOB, LIVENESS_JOB, Job, JobResult

# log(event, details, result, score) -> writes one row with the current exam phase
LogFunction = Callable[..., None]
# on_complete(run, outcome, now) -> the module that started the run handles the result
CompletionHandler = Callable[[VerificationRun, RunOutcome, float], None]


class FaceContinuity:
    """
    Detects a face being swapped during a verification run (e.g. the student does
    the head turn, then holds up a photo for the later checks):
      * the face disappears for longer than `max_gap` seconds, or
      * the face centre jumps further than `max_jump` face widths between two
        consecutive single-face frames (a real head cannot move that far in one frame).
    Gaps are not checked while `allow_gap` is True (the challenge has its own limit),
    but a jump is measured against the last box seen before the gap.
    """

    def __init__(self, max_gap: float, max_jump: float):
        self.max_gap = max_gap
        self.max_jump = max_jump
        self.reset()

    def reset(self) -> None:
        self.last_box = None
        self.missing_since: Optional[float] = None

    def update(self, now: float, analysis, allow_gap: bool = False) -> Optional[str]:
        if analysis.face_count == 0:
            if self.missing_since is None:
                self.missing_since = now
            elif not allow_gap and now - self.missing_since > self.max_gap:
                return f"face lost for {now - self.missing_since:.1f}s"
            return None
        self.missing_since = None
        if analysis.face_count != 1:     # multiple faces are handled separately
            return None
        x, y, w, h = analysis.faces[0].box
        if self.last_box is not None:
            lx, ly, lw, lh = self.last_box
            dx = (x + w / 2) - (lx + lw / 2)
            dy = (y + h / 2) - (ly + lh / 2)
            jump = (dx * dx + dy * dy) ** 0.5 / max(lw, 1)
            if jump > self.max_jump:
                return f"face jumped {jump:.2f} face widths between frames"
        self.last_box = (x, y, w, h)
        return None


_LIVENESS_EVENTS = {
    LivenessStatus.LIVE: EventType.LIVENESS_PASS,
    LivenessStatus.SPOOF: EventType.LIVENESS_FAIL,
    LivenessStatus.UNCERTAIN: EventType.LIVENESS_UNCERTAIN,
    LivenessStatus.UNAVAILABLE: EventType.LIVENESS_UNAVAILABLE,
}
_IDENTITY_EVENTS = {
    IdentityStatus.MATCH: EventType.IDENTITY_MATCH,
    IdentityStatus.MISMATCH: EventType.IDENTITY_MISMATCH,
    IdentityStatus.ERROR: EventType.IDENTITY_ERROR,
}
_CHALLENGE_EVENTS = {
    ChallengeStatus.PASSED: EventType.CHALLENGE_PASSED,
    ChallengeStatus.FAILED: EventType.CHALLENGE_FAILED,
    ChallengeStatus.UNAVAILABLE: EventType.CHALLENGE_UNAVAILABLE,
}


class VerificationRunner:
    def __init__(self, settings: Settings, log: LogFunction, worker,
                 landmarks_available: bool, rng: random.Random):
        self.settings = settings
        self._log = log
        self.worker = worker
        self.landmarks_available = landmarks_available
        self.rng = rng

        self.run: Optional[VerificationRun] = None
        self.run_id = 0
        self.pending_job: Optional[Job] = None
        self.challenge: Optional[HeadTurnChallenge] = None
        self.run_multi_face = PersistentCondition(0.5, settings.clear_tolerance_seconds)
        self.continuity = FaceContinuity(settings.continuity_max_gap_seconds,
                                         settings.continuity_max_jump)
        self.last_outcome: Optional[RunOutcome] = None
        self.last_liveness: Optional[LivenessResult] = None
        self.last_identity: Optional[IdentityOutcome] = None
        self.last_check_at: Optional[float] = None
        self.checks_completed = 0
        self._on_complete: Optional[CompletionHandler] = None

    # ------------------------------------------------------------------ runs
    def start(self, kind: str, now: float, analysis, attempt: str,
              on_complete: CompletionHandler) -> None:
        self.run_id += 1
        self.run = VerificationRun(kind, self.settings,
                                   pad_available=self.worker.liveness.available,
                                   challenge_available=self.landmarks_available,
                                   started_at=now)
        self._on_complete = on_complete
        self.pending_job = None
        self.challenge = None
        self.run_multi_face.reset()
        self.continuity.reset()
        self._log(EventType.VERIFICATION_STARTED, f"{kind} run #{self.run_id}{attempt}", kind)
        if self.run.done:
            self._complete(now)
        else:
            self.advance(now, analysis)   # submit the first job on this frame

    def advance(self, now: float, analysis) -> None:
        run = self.run
        if self.run_multi_face.update(analysis.face_count > 1, now) == "opened":
            run.abort("more than one face visible during verification")
            self._complete(now)
            return
        broken = self.continuity.update(now, analysis, allow_gap=run.step is Step.CHALLENGE)
        if broken:
            run.abort(f"face continuity broken ({broken}); possible face swap")
            self._complete(now)
            return

        if run.step in (Step.PASSIVE_LIVENESS, Step.POST_CHALLENGE_LIVENESS):
            self._submit(LIVENESS_JOB)
        elif run.step is Step.IDENTITY:
            self._submit(IDENTITY_JOB)
        elif run.step is Step.CHALLENGE:
            self._update_challenge(now, analysis)
        if self.run is not None and self.run.done:
            self._complete(now)

    def _submit(self, kind: str) -> None:
        if self.pending_job is not None:
            return
        job = Job(kind, self.run_id, self.run.fresh_after)
        if self.worker.submit(job):
            self.pending_job = job

    def _update_challenge(self, now: float, analysis) -> None:
        run = self.run
        if self.challenge is None:
            direction = select_challenge_direction(self.rng, self.settings.challenge_directions)
            self.challenge = HeadTurnChallenge(direction, self.settings, now,
                                               self.landmarks_available)
            pad = run.initial_pad.value if run.initial_pad else "UNAVAILABLE"
            self._log(EventType.CHALLENGE_REQUESTED,
                      f"turn head {direction} (attempt {run.challenge_attempts + 1}/"
                      f"{self.settings.challenge_max_attempts}); {run.challenge_reason}; "
                      f"passive PAD was {pad}", direction)
        face = analysis.primary
        yaw = face.yaw_ratio if face is not None else None
        status = self.challenge.update(now, analysis.face_count, yaw)
        if not self.challenge.finished:
            return
        challenge, self.challenge = self.challenge, None
        self._log(_CHALLENGE_EVENTS[status], challenge.detail, status.value, challenge.peak_turn)
        run.on_challenge(status, challenge.detail, now)

    def poll(self, now: float) -> None:
        """Collect finished model jobs; results of aborted runs are ignored."""
        result: Optional[JobResult] = self.worker.poll()
        while result is not None:
            if self.pending_job is not None and result.job == self.pending_job:
                self.pending_job = None
            if self.run is not None and result.job.run_id == self.run_id:
                self._handle_result(result, now)
            result = self.worker.poll()

    def _handle_result(self, result: JobResult, now: float) -> None:
        run = self.run
        if result.liveness is not None:
            stage = "post-challenge" if run.step is Step.POST_CHALLENGE_LIVENESS else "passive"
            liveness = result.liveness
            self.last_liveness = liveness
            self._log(_LIVENESS_EVENTS[liveness.status], f"{stage}: {liveness.detail}",
                      liveness.status.value, liveness.score)
            run.on_liveness(liveness, now)
        elif result.identity is not None:
            identity = result.identity
            self.last_identity = identity
            self._log(_IDENTITY_EVENTS[identity.status], identity.detail, identity.reason,
                      identity.best_distance)
            run.on_identity(identity)
        if run.done:
            self._complete(now)

    def _complete(self, now: float) -> None:
        run, self.run = self.run, None
        self.challenge = None
        outcome = run.outcome
        self.last_outcome = outcome
        self.checks_completed += 1
        self._log(EventType.VERIFICATION_COMPLETED, outcome.summary(), outcome.result.value)
        self.last_check_at = now
        handler, self._on_complete = self._on_complete, None
        handler(run, outcome, now)

    # --------------------------------------------------------------- status
    def verification_status(self, now: float) -> str:
        """Identity status for other modules' log rows (never shown to the student)."""
        outcome = self.last_outcome
        if outcome is None:
            return "identity not verified yet"
        identity = outcome.identity.value if outcome.identity else "NOT_CHECKED"
        text = f"last identity check {outcome.kind} {outcome.result.value} ({identity})"
        if self.last_check_at is not None:
            text += f" {now - self.last_check_at:.0f}s ago"
        if self.run is not None:
            text += "; a check is running now"
        return text

    def challenge_prompt(self, now: Optional[float] = None) -> Optional[Tuple[str, Optional[str]]]:
        """(text, direction-or-None) while a challenge is active."""
        if self.challenge is None or self.challenge.finished:
            return None
        arrow = self.challenge.direction if self.challenge.status is ChallengeStatus.TURN else None
        text = self.challenge.prompt
        if now is not None:
            text += f"  ({self.challenge.remaining(now):.0f}s)"
        return text, arrow
