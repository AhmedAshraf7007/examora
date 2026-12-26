"""
api/sessions.py
===============
One ManagedSession per student session (student id + exam id + session id), each
with its OWN processor (Program 1 or Program 2), event log, registered photo and
evidence folder, so frames and results of two students can never mix.

Frame path (one session):
  WebSocket bytes (JPEG) -> decode_frame() -> processor.process_*_frame(frame)
  -> per-frame view (JSON) back to the browser; warnings also to the backend webhook.

Only the newest frame is ever processed (the WebSocket layer drops older ones),
a session processes one frame at a time (its lock), and finished sessions are
kept for `result_ttl_seconds` so the backend can read results and evidence.
"""

import base64
import binascii
import hashlib
import hmac
import secrets
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import DEFAULT_SETTINGS, Settings
from ..events import EventType
from ..programs.common import Devices, SetupError
from ..programs.exam_proctoring import ExamMonitoringProcessor, test_mode_overrides
from ..programs.pre_exam import PreExamProcessor
from .config import ServerConfig
from .models import ModelRegistry
from .webhook import WebhookSender

PRE_EXAM, MONITORING = "pre_exam", "exam_monitoring"
ACTIVE, FINISHED = "active", "finished"
RECOMMENDED_FPS = 10.0


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def decode_image(data: bytes, max_bytes: int) -> np.ndarray:
    if not data:
        raise ApiError(422, "invalid_frame", "empty image")
    if len(data) > max_bytes:
        raise ApiError(413, "frame_too_large", f"image larger than {max_bytes} bytes")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ApiError(422, "invalid_frame", "not a decodable JPEG / PNG / WebP image")
    return image


def decode_frame(data: bytes, settings: Settings, max_bytes: int) -> np.ndarray:
    """JPEG bytes from the browser -> BGR ndarray, never larger than the resolution the
    models and thresholds were tuned for (frame_width x frame_height, 640x480)."""
    image = decode_image(data, max_bytes)
    height, width = image.shape[:2]
    if width > settings.frame_width or height > settings.frame_height:
        scale = min(settings.frame_width / width, settings.frame_height / height)
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return image


def decode_base64(text: str) -> bytes:
    if "," in text[:100] and text.lstrip().startswith("data:"):
        text = text.split(",", 1)[1]
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(422, "invalid_base64", "image is not valid base64")


@dataclass
class ManagedSession:
    session_id: str
    student_id: str
    exam_id: str
    program: str
    token_hash: str
    token_expires_at: float
    settings: Settings
    directory: Path
    processor: object = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    state: str = ACTIVE
    final: Optional[dict] = None
    stopping: bool = False
    connected: bool = False
    ever_connected: bool = False
    created_at: float = field(default_factory=time.monotonic)
    disconnected_at: Optional[float] = None
    finished_at: Optional[float] = None
    last_frame_at: Optional[float] = None
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    last_view: Optional[dict] = None
    notify: Optional[Callable[[], None]] = None

    @property
    def warnings_total(self) -> int:
        return len(getattr(self.processor, "violations", []))

    def ids(self) -> dict:
        return {"session_id": self.session_id, "student_id": self.student_id,
                "exam_id": self.exam_id, "program": self.program}


class SessionManager:
    def __init__(self, config: ServerConfig, devices: Devices, registry: ModelRegistry,
                 webhook: WebhookSender):
        self.config = config
        self.devices = devices
        self.registry = registry
        self.webhook = webhook
        self.sessions: Dict[str, ManagedSession] = {}
        self._lock = threading.Lock()
        (config.data_dir / "sessions").mkdir(parents=True, exist_ok=True)
        (config.data_dir / "evidence").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ lookup
    def get(self, session_id: str) -> ManagedSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise ApiError(404, "session_not_found", f"no session {session_id!r}")
        return session

    @property
    def active_count(self) -> int:
        return sum(1 for s in list(self.sessions.values()) if s.state != FINISHED)

    # ---------------------------------------------------------------- creation
    def create_pre_exam(self, request) -> Tuple[ManagedSession, str]:
        return self._create(PRE_EXAM, request)

    def create_monitoring(self, request) -> Tuple[ManagedSession, str]:
        reference_from = None
        if self.config.require_pre_exam or request.pre_exam_session_id:
            reference_from = self._check_pre_exam(request)
        return self._create(MONITORING, request, reference_from)

    def _check_pre_exam(self, request) -> ManagedSession:
        if not request.pre_exam_session_id:
            raise ApiError(403, "pre_exam_required",
                           "pre_exam_session_id of a passed pre-exam verification is required")
        pre = self.sessions.get(request.pre_exam_session_id)
        if (pre is None or pre.program != PRE_EXAM or pre.final is None
                or not pre.final.get("access_granted")
                or pre.student_id != request.student_id or pre.exam_id != request.exam_id):
            raise ApiError(403, "pre_exam_not_passed",
                           "no passed pre-exam verification for this student and exam "
                           "(or its result has expired)")
        return pre

    def _create(self, program: str, request, reference_from: Optional[ManagedSession] = None
                ) -> Tuple[ManagedSession, str]:
        config = self.config
        with self._lock:
            if request.session_id in self.sessions:
                raise ApiError(409, "session_exists",
                               f"session_id {request.session_id!r} is already in use")
            if self.active_count >= config.max_sessions:
                raise ApiError(503, "server_full",
                               f"this AI server already processes {config.max_sessions} "
                               "sessions; try another instance or later")
            # reserve the id while the (slower) set-up below runs
            placeholder = ManagedSession(request.session_id, request.student_id,
                                         request.exam_id, program, "", 0.0,
                                         DEFAULT_SETTINGS, Path("."), state=ACTIVE)
            self.sessions[request.session_id] = placeholder
        try:
            session, token = self._build(program, request, reference_from)
        except BaseException:
            with self._lock:
                self.sessions.pop(request.session_id, None)
            raise
        with self._lock:
            self.sessions[request.session_id] = session
        return session, token

    def _build(self, program: str, request, reference_from: Optional[ManagedSession]):
        config = self.config
        directory = config.data_dir / "sessions" / request.session_id
        directory.mkdir(parents=True, exist_ok=True)
        reference = directory / "reference.jpg"
        if request.reference_image:
            image = decode_image(decode_base64(request.reference_image),
                                 config.max_reference_bytes)
            if not cv2.imwrite(str(reference), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise ApiError(500, "storage_error", "registered photo could not be stored")
        elif reference_from is not None and (reference_from.directory / "reference.jpg").is_file():
            shutil.copyfile(reference_from.directory / "reference.jpg", reference)
        elif config.dev_reference is not None and config.dev_reference.is_file():
            shutil.copyfile(config.dev_reference, reference)
        else:
            raise ApiError(422, "reference_image_required",
                           "reference_image (the student's registered photo) is required")

        changes = dict(config.settings_overrides)
        changes.update(reference_image=reference, log_file=directory / "events.csv",
                       evidence_dir=config.data_dir / "evidence")
        if program == MONITORING:
            options = request.options
            changes.update(phone_detection_enabled=options.phone_detection
                           and changes.get("phone_detection_enabled", True),
                           gaze_tracking_enabled=options.eye_tracking
                           and changes.get("gaze_tracking_enabled", True),
                           evidence_enabled=options.evidence)
            if options.test_mode_interval is not None:
                if not config.allow_test_mode:
                    raise ApiError(403, "test_mode_disabled",
                                   "test_mode_interval needs EXAMORA_ALLOW_TEST_MODE=1")
                changes.update(test_mode_overrides(options.test_mode_interval))
        settings = DEFAULT_SETTINGS.with_overrides(**changes)

        token = secrets.token_urlsafe(32)
        session = ManagedSession(request.session_id, request.student_id, request.exam_id,
                                 program, _hash(token),
                                 time.monotonic() + config.token_ttl_seconds,
                                 settings, directory)
        try:
            if program == PRE_EXAM:
                processor = PreExamProcessor(settings, request.session_id, self.devices)
            else:
                processor = ExamMonitoringProcessor(
                    settings, request.session_id, request.exam_id, request.student_id,
                    self.devices, on_violation=lambda event: self._on_violation(session, event),
                    session_hook=self.registry.install if config.share_phone_model else None)
        except SetupError as exc:
            raise ApiError(422, "setup_error", str(exc))
        except RuntimeError as exc:           # no face detector at all
            raise ApiError(500, "model_init_failed", str(exc))
        session.processor = processor
        processor.start()                     # models load in the background threads
        return session, token

    # ------------------------------------------------------------ connections
    def authenticate(self, session_id: str, token: Optional[str], program: str) -> ManagedSession:
        session = self.sessions.get(session_id)
        if (session is None or session.program != program or not token or not session.token_hash
                or not hmac.compare_digest(_hash(token), session.token_hash)):
            raise ApiError(401, "unauthorized", "unknown session or wrong token")
        if not session.ever_connected and time.monotonic() > session.token_expires_at:
            raise ApiError(401, "token_expired", "the client token has expired")
        return session

    def attach(self, session: ManagedSession, notify: Callable[[], None]) -> None:
        with self._lock:
            if session.connected:
                raise ApiError(409, "already_connected",
                               "another browser connection is already open for this session")
            session.connected = session.ever_connected = True
            session.disconnected_at = None
            session.notify = notify

    def detach(self, session: ManagedSession) -> None:
        with self._lock:
            session.connected = False
            session.notify = None
            session.disconnected_at = time.monotonic()

    # ------------------------------------------------------------------ frames
    def process(self, session: ManagedSession, data: bytes) -> dict:
        """Decode and process ONE frame of this session (called from a worker thread)."""
        if session.final is not None:
            return self._final_message(session)
        if session.stopping:
            return {"type": "status", "status": "stopping"}
        try:
            frame = decode_frame(data, session.settings, self.config.max_frame_bytes)
        except ApiError as exc:
            return {"type": "error", "code": exc.code, "message": exc.message}
        finished = False
        with session.lock:
            if session.final is not None:
                return self._final_message(session)
            processor = session.processor
            now = time.monotonic()
            if (session.last_frame_at is not None
                    and now - session.last_frame_at >= self.config.stream_gap_log_seconds):
                processor.logger.log(
                    EventType.CAMERA_ERROR,
                    f"no frames received from the browser for {now - session.last_frame_at:.1f}s "
                    "(network, hidden tab or camera problem)", "STREAM_GAP",
                    phase=processor.session.phase_name if processor.session else "")
            session.last_frame_at = now
            started = time.perf_counter()
            try:
                if session.program == PRE_EXAM:
                    view = processor.process_pre_exam_frame(frame, now)
                else:
                    view = processor.process_exam_frame(frame, now)
            except Exception as exc:          # one bad frame must never end the exam
                traceback.print_exc()
                return {"type": "error", "code": "processing_error",
                        "message": f"{type(exc).__name__}: {exc}"}
            session.frames_processed += 1
            view["processing_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            view["frames_dropped"] = session.frames_dropped
            session.last_view = view
            if view.get("done"):
                self._finalize(session, "verification finished" if session.program == PRE_EXAM
                               else view.get("termination_reason") or "monitoring ended")
                finished = True
        if finished:
            self._wake(session)
            return self._final_message(session)
        return dict(view, type="result")

    def proctor_reset(self, session: ManagedSession) -> bool:
        if session.program != PRE_EXAM:
            raise ApiError(400, "wrong_program", "proctor reset is for pre-exam sessions")
        with session.lock:
            if session.final is not None:
                raise ApiError(409, "session_finished", "the verification has already finished")
            done = session.processor.proctor_reset()
        if done:
            self.webhook.send("pre_exam.proctor_reset", session.ids())
        return done

    # -------------------------------------------------------------- stopping
    def stop(self, session: ManagedSession, reason: str) -> dict:
        session.stopping = True
        with session.lock:
            if session.final is None:
                self._finalize(session, reason, requested=True)
        self._wake(session)
        return self._final_message(session)

    def _finalize(self, session: ManagedSession, reason: str, requested: bool = False) -> None:
        """Called with session.lock held: stop the processor and keep its final result."""
        processor = session.processor
        if session.program == PRE_EXAM:
            if processor.result is None:
                processor.stop(reason)
            final = processor.result_view()
            final.update(session.ids())
            self.webhook.send("pre_exam.completed", final)
        else:
            summary = processor.stop(reason)          # writes the evidence clips (blocking)
            final = {"program": MONITORING,
                     "status": "terminated" if summary["terminated"] else "stopped",
                     "done": True, "terminated": summary["terminated"],
                     "termination_reason": (summary["stopped"] if summary["terminated"]
                                            else None),
                     "summary": summary, "violations": self.violations(session)}
            final.update(session.ids())
            if summary["terminated"]:
                self.webhook.send("exam.terminated", final)
            self.webhook.send("session.stopped", final)
        session.final = final
        session.state = FINISHED
        session.finished_at = time.monotonic()

    def _final_message(self, session: ManagedSession) -> dict:
        return dict(session.final or {}, type="final")

    @staticmethod
    def _wake(session: ManagedSession) -> None:
        notify = session.notify
        if notify is not None:
            try:
                notify()
            except RuntimeError:              # the event loop is already closed
                pass

    # -------------------------------------------------------------- warnings
    def _on_violation(self, session: ManagedSession, event: dict) -> None:
        """A NEW registered violation (called while the frame is processed)."""
        vid = event["violation_id"]
        base = f"/sessions/{session.session_id}/evidence/{vid}"
        event["evidence"] = {
            "screenshot_url": f"{base}/screenshot" if event.get("has_screenshot") else None,
            "video_url": f"{base}/video" if event.get("has_video") else None,
        }
        self.webhook.send("violation", event)

    def violations(self, session: ManagedSession) -> List[dict]:
        """Warning events of a monitoring session with their evidence status (no paths)."""
        if session.program != MONITORING or session.processor is None:
            return []
        records = {r["violation_id"]: r for r in session.processor.evidence_records()}
        result = []
        for event in list(session.processor.violations):
            item = dict(event)
            record = records.get(event["violation_id"])
            if record is not None:
                item["evidence_status"] = {
                    key: record.get(key) for key in
                    ("video_status", "video_seconds", "video_codec", "video_note",
                     "screenshot_status", "review_status")
                    if record.get(key) is not None}
                item["merged_events"] = len(record.get("merged_events", []))
            result.append(item)
        return result

    def evidence_file(self, session: ManagedSession, violation_id: str, kind: str) -> Path:
        if session.program != MONITORING or session.processor.recorder is None:
            raise ApiError(404, "no_evidence", "this session has no evidence")
        if kind not in ("screenshot", "video"):
            raise ApiError(404, "unknown_kind", "kind must be screenshot or video")
        record = next((r for r in session.processor.evidence_records()
                       if r.get("violation_id") == violation_id), None)
        if record is None or not record.get(kind):
            raise ApiError(404, "evidence_not_found", f"no {kind} for {violation_id}")
        if kind == "video" and record.get("video_status") != "saved":
            raise ApiError(409, "video_not_ready",
                           f"video is {record.get('video_status', 'not available')}; "
                           "it is written a few seconds after the violation, and at the latest "
                           "when the session stops")
        root = session.processor.recorder.directory.resolve()
        path = (root / record[kind]).resolve()
        if root not in path.parents or not path.is_file():
            raise ApiError(404, "evidence_not_found", f"{kind} file missing for {violation_id}")
        return path

    # ----------------------------------------------------------- housekeeping
    def reap(self) -> None:
        """Stop abandoned sessions, forget expired results (called every few seconds)."""
        now = time.monotonic()
        for session in list(self.sessions.values()):
            if not session.token_hash:        # still being created
                continue
            if session.state != FINISHED:
                if session.connected or session.stopping:
                    continue
                if session.disconnected_at is not None:
                    if now - session.disconnected_at > self.config.reconnect_grace_seconds:
                        self.webhook.send("session.connection_lost", session.ids())
                        self.stop(session, "browser connection lost and not restored within "
                                           f"{self.config.reconnect_grace_seconds:.0f}s")
                elif now > session.token_expires_at:
                    self.stop(session, "the browser never connected")
            elif now - (session.finished_at or now) > self.config.result_ttl_seconds:
                self.forget(session)

    def forget(self, session: ManagedSession) -> None:
        with self._lock:
            self.sessions.pop(session.session_id, None)
        try:                                   # the registered photo is not kept
            (session.directory / "reference.jpg").unlink(missing_ok=True)
        except OSError:
            pass

    def shutdown(self) -> None:
        for session in list(self.sessions.values()):
            if session.state != FINISHED and session.token_hash:
                try:
                    self.stop(session, "AI server shutting down")
                except Exception:
                    traceback.print_exc()
        self.webhook.close()
