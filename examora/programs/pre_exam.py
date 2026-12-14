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
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import Settings
from ..events import EventLogger, EventType
from ..identity import IdentityStatus
from ..monitor import PRE_EXAM_STAGE, ExamSession, Phase
from .common import (EXIT_ALREADY_RUNNING, EXIT_NOT_VERIFIED, EXIT_OK, Devices, LoopResult,
                     add_common_arguments, camera_lock, check_settings, close_window,
                     run_camera_session, settings_from_args, setup_error)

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
            settings, logger, devices,
            lambda worker, landmarks, stop: ExamSession(settings, logger, worker, landmarks,
                                                        stage=PRE_EXAM_STAGE),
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
