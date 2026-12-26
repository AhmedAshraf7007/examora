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

Frames from elsewhere (the FastAPI server / the website camera, no webcam opened):
            ExamMonitoringProcessor(settings, session_id, exam_id, student_id)
                .process_exam_frame(frame)
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Callable, List, Optional

from ..config import Settings
from ..events import EventType, read_events
from ..evidence import EvidenceEventLogger, EvidenceRecorder, violation_type
from ..monitor import PROCTORING_STAGE, ExamSession, Phase
from .common import (EXIT_ALREADY_RUNNING, EXIT_OK, EXIT_SETUP, EXIT_TERMINATED, Devices,
                     FrameProcessor, add_common_arguments, camera_lock, check_settings,
                     close_window, require_settings, run_camera_session, session_view,
                     settings_from_args, setup_error)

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

        window = WINDOW + (" [TEST MODE]" if args.test_mode else "")
        loop = run_camera_session(settings, logger, devices,
                                  _proctoring_session_factory(settings, logger, recorder),
                                  _finished, window,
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
        return dict(summary, exit_code=loop.exit_code, stopped=loop.reason,
                    terminated=loop.exit_code == EXIT_TERMINATED,
                    identity_checks=session.checks_completed if session else 0,
                    incidents=_incident_counts(settings, session_id))
    finally:
        if recorder is not None:          # an error above: still write what was recorded
            recorder.close()
        lock.release()


def _proctoring_session_factory(settings, logger, recorder: Optional[EvidenceRecorder]):
    def make_session(worker, landmarks, stop):
        session = ExamSession(settings, logger, worker, landmarks, stop_event=stop,
                              stage=PROCTORING_STAGE)
        if recorder is not None:
            recorder.extra_boxes = lambda: _phone_box(session)
        return session
    return make_session


def _incident_counts(settings, session_id: str) -> dict:
    rows = [r for r in read_events(settings.log_file) if r["session_id"] == session_id]
    return dict(Counter(r["event_type"] for r in rows if r["category"] == "INCIDENT"))


class ExamMonitoringProcessor:
    """
    PROGRAM 2 without a webcam: the frames come from the caller (the FastAPI server
    receives them from the browser). Same ExamSession(stage="proctoring"), so the same
    modules and rules: random identity validation once in every 5-minute interval,
    multiple faces (incident after 3 s, exam TERMINATED after 10 continuous s), no face,
    phone detection (YOLO11), eye tracking (MediaPipe), and the same evidence
    (screenshot + clip per violation, violations.json).

        p = ExamMonitoringProcessor(settings, "S1", exam_id="E1", student_id="ST1")
        p.start()
        view = p.process_exam_frame(frame)       # every frame (BGR ndarray)
        if view["terminated"]: ...
        summary = p.stop("exam finished")        # also when terminated: writes the evidence

    `on_violation(event)` is called for every NEW registered violation (warning) with a
    plain dict (no local file paths); the same events are listed in `violations`.
    """

    def __init__(self, settings: Settings, session_id: str, exam_id: str = "",
                 student_id: str = "", devices: Optional[Devices] = None,
                 on_violation: Optional[Callable[[dict], None]] = None,
                 session_hook: Optional[Callable[[ExamSession], None]] = None):
        self.settings = settings
        self.session_id = session_id
        self.exam_id, self.student_id = exam_id, student_id
        self.on_violation = on_violation
        self.violations: List[dict] = []
        self._new: List[dict] = []
        self._seen_ids = set()
        self.summary: Optional[dict] = None
        self.logger = EvidenceEventLogger(settings.log_file, session_id, recorder=None,
                                          listener=self._on_row)
        require_settings(settings, self.logger)
        self.recorder: Optional[EvidenceRecorder] = None
        if settings.evidence_enabled:
            self.recorder = EvidenceRecorder(settings, session_id, exam_id, student_id)
            self.logger.recorder = self.recorder
        factory = _proctoring_session_factory(settings, self.logger, self.recorder)

        def make_session(worker, landmarks, stop):
            session = factory(worker, landmarks, stop)
            if session_hook is not None:     # e.g. the server's shared phone model
                session_hook(session)
            return session

        self.processor = FrameProcessor(settings, self.logger, devices or Devices(),
                                        make_session,
                                        frame_hook=self.recorder.add_frame if self.recorder else None)

    @property
    def session(self) -> Optional[ExamSession]:
        return self.processor.session

    def start(self) -> None:
        s = self.settings
        if self.processor.detector.warning:
            self.logger.log(EventType.DETECTOR_FALLBACK, self.processor.detector.warning)
        self.logger.log(EventType.SESSION_STARTED,
                        f"PROGRAM 2 exam proctoring (frames from the website); random identity "
                        f"check in every {s.identity_check_interval:.0f}s interval; "
                        f"reference={s.reference_image.name}; "
                        f"phone={'on' if s.phone_detection_enabled else 'off'}; "
                        f"eye tracking={'on' if s.gaze_tracking_enabled else 'off'}; "
                        f"evidence={'on' if self.recorder else 'off'}")
        self.processor.start()

    # ------------------------------------------------------------ violations
    def _on_row(self, row: dict, record: Optional[dict]) -> None:
        kind = violation_type(row)
        if kind is None:
            return
        if record is not None and record["violation_id"] in self._seen_ids:
            return                       # the same continuing violation: merged, no new warning
        if record is not None:
            self._seen_ids.add(record["violation_id"])
        event = {
            "violation_id": record["violation_id"] if record else f"W{len(self.violations) + 1:03d}",
            "violation_type": kind,
            "event_type": row["event_type"],
            "timestamp": row["timestamp"],
            "student_id": self.student_id,
            "exam_id": self.exam_id,
            "session_id": self.session_id,
            "details": row["details"],
            "score": float(row["score"]) if row["score"] else None,
            "has_screenshot": bool(record and record.get("screenshot")),
            "has_video": record is not None,
            "warning_number": len(self.violations) + 1,
        }
        self.violations.append(event)
        self._new.append(event)
        if self.on_violation is not None:
            self.on_violation(event)

    # ---------------------------------------------------------------- frames
    def process_exam_frame(self, frame, now: Optional[float] = None) -> dict:
        """Process one frame; returns the detection state plus any NEW violations."""
        if self.summary is not None:
            return {"program": "exam_monitoring", "status": "stopped", "done": True,
                    "terminated": self.summary.get("terminated", False),
                    "new_violations": [], "summary": self.summary}
        now = time.monotonic() if now is None else now
        analysis = self.processor.process(frame, now)
        session = self.session
        view = session_view(session, analysis, now)
        proctoring = session.proctoring
        faces, phone, gaze = proctoring.faces, proctoring.phone, proctoring.gaze
        new, self._new = self._new, []
        terminated = session.phase is Phase.TERMINATED
        view.update(
            program="exam_monitoring",
            status=("terminated" if terminated else "setup_error"
                    if session.phase is Phase.SETUP_ERROR else "loading"
                    if session.phase is Phase.STARTING else "monitoring"),
            multiple_faces=analysis.face_count > 1,
            multiple_faces_seconds=round(faces.multi_face.elapsed(now), 1),
            no_face_seconds=round(faces.no_face.elapsed(now), 1),
            phone_detected=bool(phone is not None and phone.tracker.warning_active),
            eye_status=_eye_status(gaze),
            identity_check_in_progress=session.run is not None,
            modules={"phone_detection": _module_state(phone),
                     "eye_tracking": _module_state(gaze)},
            open_incidents=[name for name, is_open in (
                ("face_missing", faces.no_face.incident_open),
                ("multiple_faces", faces.multi_face.incident_open),
                ("phone_detection", phone is not None and phone.tracker.event_open),
                ("eye_tracking", gaze is not None and gaze.tracker.incident_open)) if is_open],
            violation_detected=bool(new),
            violation_type=new[-1]["violation_type"] if new else None,
            new_violations=new,
            warnings_total=len(self.violations),
            terminated=terminated,
            termination_reason=session.termination_reason or None,
            done=terminated or session.phase is Phase.SETUP_ERROR)
        return view

    # ---------------------------------------------------------------- stop
    def stop(self, reason: str = "stopped by the exam system", timeout: float = 60.0) -> dict:
        """End monitoring: stop the model threads, finish and write every evidence clip."""
        if self.summary is not None:
            return self.summary
        session = self.session
        if session is not None and session.phase is Phase.TERMINATED:
            reason, code = f"exam terminated: {session.termination_reason}", EXIT_TERMINATED
        elif session is not None and session.phase is Phase.SETUP_ERROR:
            reason, code = f"setup error: {session.setup_error}", EXIT_SETUP
        else:
            code = EXIT_OK
        self.processor.stop(timeout=2)
        records, saved = 0, 0
        if self.recorder is not None:
            self.recorder.close(timeout)
            # this session only (the folder is per exam + student and may hold earlier sessions)
            records, saved = len(self.evidence_records()), self.recorder.saved
        self.logger.log(EventType.SESSION_ENDED,
                        f"PROGRAM 2 stopped: {reason}; checks completed: "
                        f"{session.checks_completed if session else 0}; "
                        f"evidence records: {records}; models released")
        self.summary = {
            "program": "exam_monitoring", "session_id": self.session_id,
            "exam_id": self.exam_id, "student_id": self.student_id,
            "exit_code": code, "stopped": reason, "terminated": code == EXIT_TERMINATED,
            "identity_checks": session.checks_completed if session else 0,
            "incidents": _incident_counts(self.settings, self.session_id),
            "warnings_total": len(self.violations),
            "evidence_records": records, "evidence_videos_saved": saved,
            "identity_check_interval": self.settings.identity_check_interval,
        }
        return self.summary

    def evidence_records(self) -> List[dict]:
        """This session's evidence records (violations.json entries), copied."""
        if self.recorder is None:
            return []
        return [r for r in self.recorder.snapshot()["violations"]
                if r.get("session_id") == self.session_id]


def _module_state(module) -> str:
    if module is None:
        return "disabled"
    thread = module.thread
    if not thread.loaded.is_set():
        return "loading"
    if not thread.model.available:
        return "unavailable"
    return "active" if module.active else "paused"


def _eye_status(gaze) -> str:
    """normal | looking_<direction> | calibrating | paused | unavailable | disabled | loading"""
    state = _module_state(gaze)
    if state != "active":
        return state
    if gaze.baseline is None:
        return "calibrating"
    if gaze.tracker.incident_open:
        return f"looking_{gaze.tracker.direction.lower()}"
    direction = gaze.last_direction
    return "normal" if direction in ("", "CENTER") else direction.lower()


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
