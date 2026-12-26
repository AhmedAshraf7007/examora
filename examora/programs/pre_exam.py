"""
programs/pre_exam.py
====================
PROGRAM 1 - pre-exam face verification + anti-spoofing. No backend, no network.

  1. opens the webcam, detects the face
  2. runs the existing pre-exam verification (Module A): passive anti-spoofing
     (PAD) -> random head-turn challenge -> PAD on fresh frames -> ArcFace
     against the registered photo, with the existing 3 attempts
  3. SUCCESS: shows the success message, releases the webcam, stops the model
     thread, closes the window and EXITS (verified = True, exit code 0)
     FAILURE: shows why and keeps going (retries); after 3 failed attempts the
     existing proctor retry applies: R = try again, Q = quit (verified = False,
     exit code 1)

The result is LOCAL only: the returned VerificationResult, one JSON line on
stdout and the process exit code. It does not grant access to any exam.

Program 1 never starts multiple-face detection, phone detection, eye tracking or
the periodic identity checks; those are Program 2 (exam_proctoring.py).

Run:      python pre_exam_verification.py
From code:  from examora.programs.pre_exam import verify
            result = verify()          # result.verified is True / False
Frames from elsewhere (the FastAPI server / the website camera, no webcam opened):
            PreExamProcessor(settings, session_id).process_pre_exam_frame(frame)
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import Settings
from ..events import EventLogger, EventType
from ..identity import IdentityStatus
from ..monitor import PRE_EXAM_STAGE, ExamSession, Phase
from .common import (EXIT_ALREADY_RUNNING, EXIT_NOT_VERIFIED, EXIT_OK, EXIT_SETUP, Devices,
                     FrameProcessor, LoopResult, add_common_arguments, camera_lock,
                     check_settings, close_window, require_settings, run_camera_session,
                     session_view, settings_from_args, setup_error)

WINDOW = "Examora - Program 1: Identity Verification"
NOTE = "local result only - no exam access is granted by this program"


@dataclass
class VerificationResult:
    verified: bool            # True only if identity AND liveness were confirmed
    face_valid: bool          # ArcFace matched the registered photo
    is_live: bool             # anti-spoofing: PAD LIVE before and after the head turn
    reason: str
    attempts: int             # verification runs performed
    liveness: str
    identity: str
    identity_distance: Optional[float]
    exit_code: int
    session_id: str = ""
    note: str = NOTE

    def to_json(self) -> str:
        return json.dumps(dict(asdict(self), program="pre_exam_verification"))


def _finished(session: ExamSession, now: float):
    if session.phase is Phase.VERIFIED:
        return "identity and liveness verified", EXIT_OK
    return setup_error(session)


def _banner(session: ExamSession) -> Optional[str]:
    """Failure message on screen (the green SUCCESS line comes from the session)."""
    if session.phase is Phase.BLOCKED:
        return "VERIFICATION FAILED - R: try again   Q: quit"
    outcome = session.last_outcome
    if session.phase is Phase.PRE_EXAM and session.run is None and outcome is not None \
            and outcome.result.value != "PASSED":
        return (f"VERIFICATION FAILED (attempt {session.pre_exam_attempts}/"
                f"{session.settings.max_pre_exam_attempts}) - retrying")
    return None


def _result(loop: LoopResult, session_id: str) -> VerificationResult:
    session = loop.session
    outcome = session.last_outcome if session is not None else None
    if outcome is None:
        return VerificationResult(False, False, False, loop.reason, 0, "NOT_CHECKED",
                                  "NOT_CHECKED", None, loop.exit_code, session_id)
    identity = session.runner.last_identity
    face_valid = outcome.identity is IdentityStatus.MATCH
    is_live = outcome.liveness.startswith("LIVE") and outcome.challenge_passed
    verified = loop.exit_code == EXIT_OK and face_valid and is_live
    reason = loop.reason if verified else f"{loop.reason}; last check: {outcome.summary()}"
    if verified:
        code = EXIT_OK
    else:   # quit, camera / setup problem: keep that code; never report 0 without success
        code = loop.exit_code if loop.exit_code != EXIT_OK else EXIT_NOT_VERIFIED
    return VerificationResult(verified, face_valid, is_live, reason, session.checks_completed,
                              outcome.liveness,
                              outcome.identity.value if outcome.identity else "NOT_CHECKED",
                              identity.best_distance if identity else None, code, session_id)


def _pre_exam_session_factory(settings: Settings, logger: EventLogger):
    return lambda worker, landmarks, stop: ExamSession(settings, logger, worker, landmarks,
                                                       stage=PRE_EXAM_STAGE)


class PreExamProcessor:
    """
    PROGRAM 1 without a webcam: the frames come from the caller (the FastAPI server
    receives them from the browser). Same ExamSession(stage="pre_exam"), same models,
    thresholds, head-turn challenge, 3 attempts and proctor reset as verify().

        p = PreExamProcessor(settings, session_id="S1")   # raises SetupError if unusable
        p.start()                                         # models load in the background
        view = p.process_pre_exam_frame(frame)            # every frame (BGR ndarray)
        if view["done"]: ...                              # p.result is the VerificationResult

    On success the model worker is stopped and every model thread released at once:
    nothing keeps running after the verification has passed.
    """

    def __init__(self, settings: Settings, session_id: str, devices: Optional[Devices] = None,
                 logger: Optional[EventLogger] = None):
        self.settings = settings
        self.session_id = session_id
        self.logger = logger or EventLogger(settings.log_file, session_id=session_id)
        require_settings(settings, self.logger)
        self.processor = FrameProcessor(settings, self.logger, devices or Devices(),
                                        _pre_exam_session_factory(settings, self.logger))
        self.result: Optional[VerificationResult] = None
        self._last_view: Optional[dict] = None

    @property
    def session(self) -> Optional[ExamSession]:
        return self.processor.session

    def start(self) -> None:
        if self.processor.detector.warning:
            self.logger.log(EventType.DETECTOR_FALLBACK, self.processor.detector.warning)
        self.logger.log(EventType.SESSION_STARTED,
                        f"PROGRAM 1 pre-exam verification (frames from the website); "
                        f"reference={self.settings.reference_image.name}")
        self.processor.start()

    def process_pre_exam_frame(self, frame, now: Optional[float] = None) -> dict:
        """Process one frame; returns what the student should see plus the result fields."""
        if self.result is not None:
            return self.result_view()
        now = time.monotonic() if now is None else now
        analysis = self.processor.process(frame, now)
        session = self.session
        done = _finished(session, now)
        view = session_view(session, analysis, now)
        banner = _banner(session)
        if banner:
            view["alerts"].insert(0, banner)
        if done is not None:
            self._finish(LoopResult(session, done[0], done[1]))
            return dict(view, **self.result_view())
        outcome = session.last_outcome
        view.update(
            program="pre_exam",
            status=self._status(session),
            attempt=session.pre_exam_attempts,
            max_attempts=self.settings.max_pre_exam_attempts,
            check_in_progress=session.run is not None,
            face_verified=(None if outcome is None
                           else outcome.identity is IdentityStatus.MATCH),
            liveness_passed=(None if outcome is None else
                             outcome.liveness.startswith("LIVE") and outcome.challenge_passed),
            access_granted=False,
            done=False)
        self._last_view = view
        return view

    @staticmethod
    def _status(session: ExamSession) -> str:
        if session.phase is Phase.STARTING:
            return "loading"
        if session.phase is Phase.BLOCKED:
            return "blocked"            # 3 attempts failed: proctor_reset() allows new ones
        if session.challenge is not None:
            return "challenge"
        return "in_progress"

    def proctor_reset(self, now: Optional[float] = None) -> bool:
        """The existing proctor retry (R key): new attempts after a BLOCKED session."""
        if self.result is not None or self.session is None:
            return False
        return self.session.proctor_reset(time.monotonic() if now is None else now)

    def stop(self, reason: str = "stopped before verification finished") -> VerificationResult:
        """End the verification now (not verified unless it had already passed)."""
        if self.result is None:
            self._finish(LoopResult(self.session, reason, EXIT_NOT_VERIFIED, quit_by_user=True))
        return self.result

    def _finish(self, loop: LoopResult) -> None:
        self.processor.stop()           # worker + model threads released immediately
        self.result = _result(loop, self.session_id)
        self.logger.log(EventType.SESSION_ENDED,
                        f"PROGRAM 1 finished: verified={self.result.verified}; "
                        f"{self.result.reason}; models released",
                        "PASSED" if self.result.verified else "NOT_VERIFIED")

    def result_view(self) -> dict:
        r = self.result
        return {"program": "pre_exam",
                "status": "success" if r.verified else
                          ("setup_error" if r.exit_code == EXIT_SETUP else "failed"),
                "face_verified": r.face_valid, "liveness_passed": r.is_live,
                "access_granted": r.verified, "done": True,
                "result": asdict(r)}


def verify(settings: Optional[Settings] = None, devices: Optional[Devices] = None,
           success_display_seconds: float = 1.5) -> VerificationResult:
    """Run Program 1 in this process and return its local result. The webcam, the
    model thread and the window are released before this returns."""
    devices = devices or Devices()
    if settings is None:
        settings = settings_from_args(parse_args([]), devices)
    session_id = "verify-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    logger = EventLogger(settings.log_file, session_id=session_id)

    def failed(code: int, reason: str) -> VerificationResult:
        return VerificationResult(False, False, False, reason, 0, "NOT_CHECKED",
                                  "NOT_CHECKED", None, code, session_id)

    code = check_settings(settings, logger)
    if code is not None:
        return failed(code, "settings or registered photo unusable (see the event log)")
    lock = camera_lock()
    if not lock.acquire():
        return failed(EXIT_ALREADY_RUNNING, "another Examora camera program is running")
    try:
        logger.log(EventType.SESSION_STARTED,
                   f"PROGRAM 1 pre-exam verification; reference={settings.reference_image.name}")
        loop = run_camera_session(
            settings, logger, devices, _pre_exam_session_factory(settings, logger),
            _finished, WINDOW, banner=_banner,
            quit_code=lambda session: EXIT_NOT_VERIFIED)
        # The webcam, the model thread and the module threads are released here.
        result = _result(loop, session_id)
        close_window(devices, WINDOW, loop.last_frame if result.verified else None,
                     success_display_seconds)
        logger.log(EventType.SESSION_ENDED,
                   f"PROGRAM 1 finished: verified={result.verified}; {result.reason}; "
                   "webcam released", "PASSED" if result.verified else "NOT_VERIFIED")
        return result
    finally:
        lock.release()


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Examora Program 1: pre-exam face verification + anti-spoofing. "
                    "Exits with code 0 (verified) or 1 (not verified).")
    parser.add_argument("--result-file", type=Path,
                        help="also write the JSON result to this file")
    parser.add_argument("--success-display", type=float, default=1.5,
                        help="seconds the SUCCESS screen stays up before exiting (default 1.5)")
    add_common_arguments(parser)
    return parser.parse_args(argv)


def main(argv=None, devices: Optional[Devices] = None) -> int:
    args = parse_args(argv)
    devices = devices or Devices()
    result = verify(settings_from_args(args, devices), devices, args.success_display)
    if result.verified:
        print(f"VERIFICATION SUCCESS: verified=True (identity {result.identity}, "
              f"liveness {result.liveness})", flush=True)
    else:
        print(f"VERIFICATION FAILED: verified=False ({result.reason})", flush=True)
    print(result.to_json(), flush=True)
    if args.result_file:
        args.result_file.write_text(result.to_json(), encoding="utf-8")
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
