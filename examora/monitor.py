"""
monitor.py
==========
ExamSession: the examination workflow. Called once per camera frame from the
main thread; it never runs a model itself (that is the worker's and the
analyser threads' job), so it is cheap and testable with fakes and a fake clock.

Phases and the module responsible for each
------------------------------------------
  STARTING     models are loading in the background
  SETUP_ERROR  the exam cannot start (ArcFace / reference photo / passive PAD /
               landmarks for the mandatory challenge unavailable). Nothing is bypassed.
  PRE_EXAM     Module A, pre_exam_verification.py: one run must PASS (face ->
               passive PAD -> mandatory head-turn challenge -> fresh PAD -> ArcFace)
  MONITORING   proctoring/controller.py runs the during-exam modules:
               B periodic validation, C multiple faces, D phone, E eye tracking
  BLOCKED      pre-exam attempts exhausted; a proctor must review (R key)
  VERIFIED     stage "pre_exam" only: Module A passed; the program stops here
  TERMINATED   a termination rule ended the exam (multiple faces for 10 s)

Stages (which part of the workflow this process runs)
-----------------------------------------------------
  "full"        STARTING -> PRE_EXAM -> MONITORING in one process (main.py)
  "pre_exam"    Program 1: STARTING -> PRE_EXAM -> VERIFIED; never monitors
  "proctoring"  Program 2: STARTING -> MONITORING; never runs the pre-exam gate

Modules A and B share one VerificationRunner (verification_runner.py), so a
check never overlaps another. Every module logs through the same EventLogger;
incidents are logged once per state change and the exam is never ended
automatically.
"""

import random
import threading
from enum import Enum
from typing import List, Optional, Tuple

from .conditions import ALERT, INFO, MUTED, OK, WARN, PersistentCondition  # noqa: F401 (re-exported)
from .config import Settings
from .events import EventLogger, EventType
from .flow import RunResult
from .pre_exam_verification import PreExamVerification
from .proctoring.controller import ProctoringController
from .verification_runner import FaceContinuity, VerificationRunner  # noqa: F401 (re-exported)


class Phase(Enum):
    STARTING = "STARTING"
    SETUP_ERROR = "SETUP_ERROR"
    PRE_EXAM = "PRE_EXAM"
    MONITORING = "MONITORING"
    BLOCKED = "BLOCKED"
    VERIFIED = "VERIFIED"
    TERMINATED = "TERMINATED"


FULL, PRE_EXAM_STAGE, PROCTORING_STAGE = "full", "pre_exam", "proctoring"
STAGES = (FULL, PRE_EXAM_STAGE, PROCTORING_STAGE)


class ExamSession:
    def __init__(self, settings: Settings, logger: EventLogger, worker,
                 landmarks_available: bool, rng: Optional[random.Random] = None,
                 stop_event: Optional[threading.Event] = None, stage: str = FULL):
        """
        `stop_event` (the application's) enables the phone / eye-tracking modules
        configured in `settings`; without it only the face-based modules run.
        `stage` selects which part of the workflow this process runs (see module doc).
        """
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        self.stage = stage
        if stage == PRE_EXAM_STAGE:
            stop_event = None          # Program 1 never creates the during-exam model threads
        self.settings = settings
        self.logger = logger
        self.worker = worker
        self.landmarks_available = landmarks_available
        self.rng = rng or random.SystemRandom()

        self.phase = Phase.STARTING
        self.setup_error = ""

        self.runner = VerificationRunner(settings, self._log, worker, landmarks_available,
                                         self.rng)
        self.pre_exam = PreExamVerification(settings, self._log, self.runner,
                                            on_passed=self._start_monitoring,
                                            on_blocked=self._block)
        self.proctoring = ProctoringController(settings, self._log, self.runner, self.rng,
                                               stop_event)

    # ------------------------------------------------------------------ helpers
    @property
    def phase_name(self) -> str:
        return self.phase.value if self.phase in (Phase.PRE_EXAM, Phase.MONITORING) else ""

    def _log(self, event: EventType, details: str = "", result: str = "",
             score: Optional[float] = None) -> None:
        self.logger.log(event, details, result, score, self.phase_name)

    # Read-only views kept for the preview, the application and the tests.
    @property
    def run(self):
        return self.runner.run

    @property
    def challenge(self):
        return self.runner.challenge

    @property
    def last_outcome(self):
        return self.runner.last_outcome

    @property
    def checks_completed(self) -> int:
        return self.runner.checks_completed

    @property
    def schedule(self):
        return self.proctoring.periodic.schedule

    @property
    def pre_exam_attempts(self) -> int:
        return self.pre_exam.attempts

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Start loading the during-exam models in the background."""
        self.proctoring.start_threads()

    def stop(self, timeout: float = 2.0) -> None:
        """Exam ended: close open incidents, stop the module threads, release models."""
        self.proctoring.stop(timeout)

    # --------------------------------------------------------------- main entry
    def update(self, now: float, analysis, frame=None) -> None:
        """Advance the session by one camera frame (`frame` feeds the model threads)."""
        if frame is not None:
            self.proctoring.distribute(frame, now)
        if self.phase is Phase.STARTING:
            self._check_models_ready(now)
        self.runner.poll(now)

        if self.phase is Phase.MONITORING:
            self.proctoring.update(now, analysis)
            if self.proctoring.termination_reason:
                self.phase = Phase.TERMINATED          # the exam has ended; no more checks
        elif self.runner.run is not None:
            self.runner.advance(now, analysis)
        elif self.phase is Phase.PRE_EXAM:
            self.pre_exam.update(now, analysis)

        self.proctoring.update_models(now, self.phase is Phase.MONITORING,
                                      self.runner.challenge is not None,
                                      self.runner.verification_status(now))

    def proctor_reset(self, now: float) -> bool:
        """Allow new pre-exam attempts after a proctor has reviewed a BLOCKED session."""
        if self.phase is not Phase.BLOCKED:
            return False
        self.phase = Phase.PRE_EXAM
        self.pre_exam.proctor_reset(now)
        return True

    def verification_status(self, now: float) -> str:
        """Identity status for other modules' log rows (never shown to the student)."""
        return self.runner.verification_status(now)

    # ------------------------------------------------------------ transitions
    def _check_models_ready(self, now: float) -> None:
        if self.worker.loading:
            return
        identity, liveness = self.worker.identity, self.worker.liveness
        if not identity.available:
            self.phase = Phase.SETUP_ERROR
            self.setup_error = identity.error
            event = (EventType.REFERENCE_IMAGE_ERROR if identity.error_kind == "REFERENCE"
                     else EventType.MODEL_INIT_FAILED)
            self.logger.log(event, self.setup_error, "FAILED")
            return

        model = getattr(liveness, "MODEL_DESCRIPTION", "")
        self.logger.log(EventType.MODELS_READY,
                        f"ArcFace READY; passive PAD {liveness.state}"
                        f"{f' ({model})' if model else ''}; landmarks "
                        f"{'available' if self.landmarks_available else 'UNAVAILABLE'}")
        if not liveness.available:
            self.logger.log(EventType.LIVENESS_UNAVAILABLE,
                            f"passive PAD model unavailable: {liveness.error or liveness.state}",
                            "UNAVAILABLE")
        if not self.landmarks_available:
            self.logger.log(EventType.CHALLENGE_UNAVAILABLE,
                            "facial landmarks unavailable; head-turn challenge cannot be evaluated",
                            "UNAVAILABLE")

        if self.settings.pre_exam_challenge_required and not self.landmarks_available:
            self.phase = Phase.SETUP_ERROR
            self.setup_error = ("Mandatory head-turn challenge unavailable (facial landmarks "
                                "missing) - exam cannot start")
            self.logger.log(EventType.EXAM_START_BLOCKED, self.setup_error, "INCONCLUSIVE")
            return
        if not liveness.available:     # no bypass: a challenge alone never authorises
            self.phase = Phase.SETUP_ERROR
            self.setup_error = ("Passive anti-spoofing unavailable - exam cannot start "
                                f"({liveness.error or liveness.state})")
            self.logger.log(EventType.EXAM_START_BLOCKED, self.setup_error, "INCONCLUSIVE")
            return
        if self.stage == PROCTORING_STAGE:      # Program 2 starts monitoring directly; it
            # does not check Program 1's result (that link comes with the backend later)
            self._start_monitoring(now)
            return
        self.phase = Phase.PRE_EXAM
        self.pre_exam.begin(now)

    def _start_monitoring(self, now: float) -> None:
        """Module A passed: the exam starts and the proctoring modules take over."""
        if self.stage == PRE_EXAM_STAGE:        # Program 1 stops at the verified result
            self.phase = Phase.VERIFIED
            return
        self.phase = Phase.MONITORING
        self.proctoring.begin_exam(now)

    @property
    def termination_reason(self) -> str:
        return self.proctoring.termination_reason

    def _block(self) -> None:
        self.phase = Phase.BLOCKED

    # ------------------------------------------------------------- UI helpers
    def challenge_prompt(self, now: Optional[float] = None) -> Optional[Tuple[str, Optional[str]]]:
        """(text, direction-or-None) while a challenge is active."""
        return self.runner.challenge_prompt(now)

    def alerts(self, now: float) -> List[str]:
        """Warning banners from the during-exam modules."""
        return self.proctoring.alerts(now)

    def debug_text(self) -> str:
        return self.proctoring.debug_text()

    def status_lines(self, now: float, analysis) -> List[Tuple[str, str]]:
        """Up to three (text, level) lines for the preview overlay."""
        return [self._main_status(now, analysis), self._verification_status(),
                (self._info_line(now, analysis), MUTED)]

    def _main_status(self, now: float, analysis) -> Tuple[str, str]:
        if self.phase is Phase.STARTING:
            return "LOADING AI MODELS... PLEASE WAIT", WARN
        if self.phase is Phase.SETUP_ERROR:
            return f"EXAM CANNOT START: {self.setup_error}"[:110], ALERT
        if self.phase is Phase.BLOCKED:
            return "VERIFICATION NOT PASSED - PLEASE CONTACT THE PROCTOR", ALERT
        if self.phase is Phase.VERIFIED:
            return "VERIFICATION SUCCESS - IDENTITY AND LIVENESS CONFIRMED", OK
        if self.phase is Phase.TERMINATED:
            return "EXAM TERMINATED - MORE THAN ONE PERSON VISIBLE", ALERT
        if not analysis.valid:
            return "CAMERA FRAME INVALID", ALERT
        if self.phase is Phase.PRE_EXAM:
            return self.pre_exam.main_status(now, analysis)
        return self.proctoring.main_status(now)

    def _verification_status(self) -> Tuple[str, str]:
        run = self.runner.run
        if run is not None:
            return f"CHECK IN PROGRESS: {run.step.value.replace('_', ' ')}", INFO
        outcome = self.runner.last_outcome
        if outcome is None:
            return "IDENTITY NOT VERIFIED YET", MUTED
        identity = outcome.identity.value if outcome.identity else "NOT CHECKED"
        text = f"LAST CHECK {outcome.result.value}: identity {identity}, liveness {outcome.liveness}"
        level = {RunResult.PASSED: OK, RunResult.FAILED: ALERT}.get(outcome.result, WARN)
        return text, level

    def _info_line(self, now: float, analysis) -> str:
        # Deliberately NO countdown or hint about the next identity check during the exam.
        text = f"Faces: {analysis.face_count} | Phase: {self.phase.value}"
        if self.phase is Phase.PRE_EXAM:
            text += f" | {self.pre_exam.attempt_text()}"
        return text
