"""
programs/exam_proctoring.py
===========================
PROGRAM 2 - AI proctoring DURING the exam. Independent of Program 1: it is
started on its own and needs no backend, no website and no running Program 1.

Once the models are loaded it starts monitoring straight away (no pre-exam
step) and runs the existing during-exam modules until you stop it (Q / closing
the window) or the exam is terminated:

  B  random identity validation once in every 5-minute interval (ArcFace + PAD)
  C  multiple faces: incident after 3 s, exam TERMINATED after 10 continuous s
     (also the no-face incident after 5 s)
  D  mobile phone detection (YOLO11 ONNX model)
  E  eye tracking (MediaPipe Face Landmarker)

Every violation is written to the event log (logs/examora_events.csv) with this
run's session id. On exit the webcam, the model threads and the window are released.

Run:        python exam_proctoring.py
Test mode:  python exam_proctoring.py --test-mode               (one check per 60 s)
            python exam_proctoring.py --test-mode --interval 30
The production setting (identity_check_interval = 300 s in config.py) is not changed.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from typing import Optional

from ..events import EventType, read_events
from ..evidence import EvidenceEventLogger, EvidenceRecorder
from ..monitor import PROCTORING_STAGE, ExamSession, Phase
from .common import (EXIT_ALREADY_RUNNING, EXIT_OK, EXIT_TERMINATED, Devices,
                     add_common_arguments, camera_lock, check_settings, close_window,
                     run_camera_session, settings_from_args, setup_error)

WINDOW = "Examora - Program 2: Exam Proctoring"
TEST_MODE_DEFAULT_INTERVAL = 60.0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Examora Program 2: during-exam proctoring (face validation, multiple "
                    "faces, phone detection, eye tracking). Q stops it.")
    parser.add_argument("--test-mode", action="store_true",
                        help="TEST MODE: shorter random-validation interval (default 60 s); "
                             "config.py is not changed")
    parser.add_argument("--interval", type=float,
                        help="interval in seconds for --test-mode (default 60)")
    parser.add_argument("--no-phone", action="store_true", help="disable phone detection")
    parser.add_argument("--no-gaze", action="store_true", help="disable eye tracking")
    parser.add_argument("--exam-id", default="",
                        help="exam id for the evidence folder (default: a local session id)")
    parser.add_argument("--student-id", default="",
                        help="student id for the evidence folder (default: a local session id)")
    parser.add_argument("--no-evidence", action="store_true",
                        help="do not save screenshots / videos of violations")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    if args.interval is not None and not args.test_mode:
        parser.error("--interval is only allowed together with --test-mode")
    return args


def test_mode_overrides(interval: float) -> dict:
    """Shorter interval for testing; the gap / margin shrink with it so the
    random moment still has room inside the interval."""
    if interval < 10:
        raise SystemExit("--interval must be at least 10 seconds")
    return {"identity_check_interval": interval,
            "verification_min_gap_seconds": min(15.0, interval * 0.2),
            "verification_end_margin_seconds": min(10.0, interval * 0.1)}


def _finished(session: ExamSession, now: float):
    if session.phase is Phase.TERMINATED:
        return f"exam terminated: {session.termination_reason}", EXIT_TERMINATED
    return setup_error(session)


def run(args, devices: Optional[Devices] = None) -> dict:
    devices = devices or Devices()
    extra = {}
    if args.test_mode:
        extra.update(test_mode_overrides(args.interval or TEST_MODE_DEFAULT_INTERVAL))
    if args.no_phone:
        extra["phone_detection_enabled"] = False
    if args.no_gaze:
        extra["gaze_tracking_enabled"] = False
    if args.no_evidence:
        extra["evidence_enabled"] = False
    settings = settings_from_args(args, devices, **extra)
    session_id = "proctor-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    summary = {"program": "exam_proctoring", "session_id": session_id,
               "test_mode": args.test_mode,
               "identity_check_interval": settings.identity_check_interval}
    logger = EvidenceEventLogger(settings.log_file, session_id, recorder=None)

    code = check_settings(settings, logger)
    if code is not None:
        return dict(summary, exit_code=code, stopped="settings or registered photo unusable")
    lock = camera_lock()
    if not lock.acquire():
        return dict(summary, exit_code=EXIT_ALREADY_RUNNING,
                    stopped="another Examora camera program is running")
    recorder: Optional[EvidenceRecorder] = None
    try:
        if settings.evidence_enabled:
            recorder = EvidenceRecorder(settings, session_id, args.exam_id, args.student_id)
            logger.recorder = recorder
            summary["evidence_folder"] = str(recorder.directory)
        mode = (f"TEST MODE: one random identity check every {settings.identity_check_interval:.0f}s"
                if args.test_mode else "random identity check in every 300s interval")
        if args.test_mode:
            print(f"[{mode}] (production setting unchanged: 300s)", flush=True)
        logger.log(EventType.SESSION_STARTED,
                   f"PROGRAM 2 exam proctoring; {mode}; reference={settings.reference_image.name}; "
                   f"phone={'on' if settings.phone_detection_enabled else 'off'}; "
                   f"eye tracking={'on' if settings.gaze_tracking_enabled else 'off'}; "
                   f"evidence={recorder.directory if recorder else 'off'}")

        def make_session(worker, landmarks, stop):
            session = ExamSession(settings, logger, worker, landmarks, stop_event=stop,
                                  stage=PROCTORING_STAGE)
            if recorder is not None:
                recorder.extra_boxes = lambda: _phone_box(session)
            return session

        window = WINDOW + (" [TEST MODE]" if args.test_mode else "")
        loop = run_camera_session(settings, logger, devices, make_session, _finished, window,
                                  frame_hook=recorder.add_frame if recorder else None)
        close_window(devices, window, loop.last_frame if loop.exit_code == EXIT_TERMINATED
                     else None, 3.0)
        if recorder is not None:          # finish and write every clip before reporting
            recorder.close()
            recorder, closed = None, recorder
            summary["evidence_records"] = len(closed.records)
            summary["evidence_videos_saved"] = closed.saved
        session = loop.session
        logger.log(EventType.SESSION_ENDED,
                   f"PROGRAM 2 stopped: {loop.reason}; checks completed: "
                   f"{session.checks_completed if session else 0}; "
                   f"evidence records: {summary.get('evidence_records', 0)}; webcam released")
        rows = [r for r in read_events(settings.log_file) if r["session_id"] == session_id]
        incidents = Counter(r["event_type"] for r in rows if r["category"] == "INCIDENT")
        return dict(summary, exit_code=loop.exit_code, stopped=loop.reason,
                    terminated=loop.exit_code == EXIT_TERMINATED,
                    identity_checks=session.checks_completed if session else 0,
                    incidents=dict(incidents))
    finally:
        if recorder is not None:          # an error above: still write what was recorded
            recorder.close()
        lock.release()


def _phone_box(session: ExamSession):
    """The phone box for the evidence screenshot while a phone event is open."""
    phone = session.proctoring.phone
    if phone is None or not phone.tracker.event_open or phone.tracker.last_box is None:
        return []
    return [(phone.tracker.last_box, f"phone {phone.tracker.peak_confidence:.2f}")]


def main(argv=None, devices: Optional[Devices] = None) -> int:
    summary = run(parse_args(argv), devices)
    print(("EXAM TERMINATED: " if summary.get("terminated") else "PROCTORING STOPPED: ")
          + summary["stopped"], flush=True)
    print(json.dumps(summary), flush=True)
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
