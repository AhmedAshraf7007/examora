"""
evidence.py
===========
Violation evidence for PROGRAM 2 (during-exam proctoring): for every violation
that the existing violation system registers (an INCIDENT row in the event log),
a JPG screenshot and an MP4 clip are saved for instructor review.

    image/                                   (evidence_dir)
      exam_<exam id>/
        student_<student id>/
          screenshots/phone_detection_001_20261212-143000.jpg
          videos/phone_detection_001_20261212-143000.mp4
          violations.json                     one record per violation, review PENDING

Which violations (existing log events -> evidence type)
  PHONE_DETECTED                         phone_detection
  MULTIPLE_FACES                         multiple_faces
  EXAM_TERMINATED                        exam_terminated   (multiple faces for 10 s)
  GAZE_AWAY                              eye_tracking
  REVIEW_REQUIRED, identity MISMATCH     face_mismatch     (random 5-minute validation)
  REVIEW_REQUIRED, other failure         face_validation_failed (spoof, failed challenge)
  VERIFICATION_MISSED                    face_validation_failed (no validation possible)
  FACE_MISSING                           face_missing
Nothing else is recorded: no evidence per detection frame, no full-exam recording.

How
  * add_frame() is called by the camera loop with the frame it already read (no
    second camera). A rolling buffer keeps the last `evidence_pre_seconds` of
    frames at `evidence_fps` (copies; the AI modules' frames are never changed).
  * A violation starts a recording: the buffered 5 s + the next
    `evidence_post_seconds`. The screenshot is the current frame with the face
    boxes (and the phone box) drawn on a COPY, full resolution.
  * The same violation type again while its clip is still recording is merged
    into that record (no duplicate files); a different type gets its own clip,
    so overlapping violations each keep their full evidence.
  * Encoding and writing happen on a background thread; the camera loop only
    copies frames. close() finishes every clip (cut short if the exam ended
    first, marked "truncated") and waits for all files to be written.
"""

import json
import os
import queue
import re
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2

from .config import Settings
from .events import EventLogger, EventType

Box = Tuple[int, int, int, int]
ExtraBoxes = Callable[[], List[Tuple[Box, str]]]

RED, GREEN, ORANGE, WHITE = (50, 50, 230), (60, 200, 60), (0, 150, 255), (255, 255, 255)

# H.264 through Windows Media Foundation plays in every player; OpenCV's own FFMPEG
# H.264 needs an extra OpenH264 DLL, so MPEG-4 Part 2 ("mp4v") is the fallback.
_VIDEO_CODECS = ([("avc1", cv2.CAP_MSMF)] if os.name == "nt" else []) + [("mp4v", cv2.CAP_FFMPEG)]


def violation_type(row: Dict[str, str]) -> Optional[str]:
    """Evidence type for a logged row, or None if it is not a registered violation."""
    if row.get("category") != "INCIDENT":
        return None
    event = row.get("event_type")
    if event == EventType.REVIEW_REQUIRED.value:
        if row.get("phase") != "MONITORING":
            return None
        return ("face_mismatch" if "identity=MISMATCH" in row.get("details", "")
                else "face_validation_failed")
    return {
        EventType.PHONE_DETECTED.value: "phone_detection",
        EventType.MULTIPLE_FACES.value: "multiple_faces",
        EventType.EXAM_TERMINATED.value: "exam_terminated",
        EventType.GAZE_AWAY.value: "eye_tracking",
        EventType.VERIFICATION_MISSED.value: "face_validation_failed",
        EventType.FACE_MISSING.value: "face_missing",
    }.get(event)


def _safe(identifier: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", identifier).strip("_") or "unknown"


@dataclass
class _Recording:
    record: Dict[str, Any]
    video_path: Path
    trigger_at: float
    end_at: float
    hard_end: float
    frames: List[Tuple[float, Any]] = field(default_factory=list)


class EvidenceRecorder:
    def __init__(self, settings: Settings, session_id: str, exam_id: str = "",
                 student_id: str = "", clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.session_id = session_id
        self.ids_temporary = not (exam_id and student_id)
        self.exam_id = exam_id or f"local-{session_id}"
        self.student_id = student_id or f"local-{session_id}"
        self.clock = clock
        self.directory = (Path(settings.evidence_dir) / f"exam_{_safe(self.exam_id)}"
                          / f"student_{_safe(self.student_id)}")
        self.screenshot_dir = self.directory / "screenshots"
        self.video_dir = self.directory / "videos"
        self.json_path = self.directory / "violations.json"
        for folder in (self.screenshot_dir, self.video_dir):
            folder.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self.records: List[Dict[str, Any]] = self._load_records()
        self._sequence = max((int(r["violation_id"][1:]) for r in self.records
                              if str(r.get("violation_id", "")).startswith("V")
                              and str(r["violation_id"])[1:].isdigit()), default=0)
        self._buffer: Deque[Tuple[float, Any]] = deque()
        self._last_kept = float("-inf")
        self._latest: Optional[Tuple[float, Any, Any]] = None     # (time, frame, analysis)
        self._active: List[_Recording] = []
        self.extra_boxes: ExtraBoxes = lambda: []
        self.saved = 0
        self._writer = _EvidenceWriter(self)
        self._writer.start()

    # ------------------------------------------------------------ camera loop
    def add_frame(self, frame, analysis=None, now: Optional[float] = None) -> None:
        """Every camera frame (main thread). Cheap: a copy of at most evidence_fps frames/s."""
        now = self.clock() if now is None else now
        self._latest = (now, frame, analysis)
        if now - self._last_kept >= 1.0 / self.settings.evidence_fps - 1e-6:
            self._last_kept = now
            item = (now, frame.copy())
            self._buffer.append(item)
            for recording in self._active:
                if now <= recording.end_at:
                    recording.frames.append(item)
        cutoff = now - self.settings.evidence_pre_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()
        for recording in [r for r in self._active if now >= r.end_at]:
            self._finish(recording, truncated=False)

    # --------------------------------------------------------------- violations
    def on_event(self, row: Dict[str, str], now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Called for every logged row; acts only on registered violations."""
        kind = violation_type(row)
        if kind is None:
            return None
        now = self.clock() if now is None else now
        s = self.settings
        same = next((r for r in self._active if r.record["violation_type"] == kind), None)
        if same is not None:                       # continuing violation: no new files
            same.end_at = min(same.hard_end, max(same.end_at, now + s.evidence_post_seconds))
            with self._lock:
                same.record.setdefault("merged_events", []).append(
                    {"timestamp": row["timestamp"], "event_type": row["event_type"],
                     "details": row["details"]})
            self._writer.save_json()
            return same.record

        with self._lock:
            self._sequence += 1
            number = self._sequence
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{kind}_{number:03d}_{stamp}"
        record = {
            "violation_id": f"V{number:03d}",
            "violation_type": kind,
            "event_type": row["event_type"],
            "timestamp": row["timestamp"],
            "student_id": self.student_id,
            "exam_id": self.exam_id,
            "session_id": self.session_id,
            "ids_temporary": self.ids_temporary,
            "screenshot": f"screenshots/{name}.jpg",
            "video": f"videos/{name}.mp4",
            "confidence": float(row["score"]) if kind == "phone_detection" and row["score"] else None,
            "score": float(row["score"]) if row["score"] else None,
            "details": row["details"],
            "video_status": "recording",
            "review_status": "PENDING",
        }
        with self._lock:
            self.records.append(record)
        if self._latest is not None:
            self._writer.save_screenshot(self.directory / record["screenshot"],
                                         self._annotate(record), record)
        else:                                      # no camera frame yet: nothing to show
            record["screenshot"] = None
        pre = [item for item in self._buffer if item[0] >= now - s.evidence_pre_seconds]
        self._active.append(_Recording(record, self.directory / record["video"], now,
                                       now + s.evidence_post_seconds,
                                       now + s.evidence_max_clip_seconds - s.evidence_pre_seconds,
                                       list(pre)))
        self._writer.save_json()
        return record

    def _annotate(self, record: Dict[str, Any]):
        """Screenshot: a COPY of the current frame with the detection boxes drawn."""
        _, frame, analysis = self._latest
        image = frame.copy()
        if analysis is not None:
            colour = GREEN if analysis.face_count == 1 else RED
            for face in analysis.faces:
                x, y, w, h = face.box
                cv2.rectangle(image, (x, y), (x + w, y + h), colour, 2)
        for (x, y, w, h), label in self.extra_boxes():
            cv2.rectangle(image, (x, y), (x + w, y + h), ORANGE, 2)
            cv2.putText(image, label, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        ORANGE, 1, cv2.LINE_AA)
        text = f"{record['violation_id']} {record['violation_type']} {record['timestamp']}"
        cv2.putText(image, text, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    WHITE, 1, cv2.LINE_AA)
        return image

    def _finish(self, recording: _Recording, truncated: bool) -> None:
        self._active.remove(recording)
        self._writer.save_video(recording, truncated)

    # ---------------------------------------------------------------- lifecycle
    def close(self, timeout: float = 60.0) -> None:
        """Exam ended: finish every clip with the frames available, write everything,
        stop the writer thread and free the buffer."""
        for recording in list(self._active):
            self._finish(recording, truncated=True)
        self._writer.stop(timeout)
        self._buffer.clear()
        self._latest = None

    @property
    def writer_alive(self) -> bool:
        return self._writer.is_alive()

    def _load_records(self) -> List[Dict[str, Any]]:
        if not self.json_path.is_file():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            return list(data.get("violations", []))
        except (OSError, ValueError):
            broken = self.json_path.with_suffix(f".unreadable-{int(time.time())}.json")
            self.json_path.rename(broken)                # keep it, never overwrite it
            return []

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"student_id": self.student_id, "exam_id": self.exam_id,
                    "ids_temporary": self.ids_temporary,
                    "violations": json.loads(json.dumps(self.records))}


class _EvidenceWriter(threading.Thread):
    """Writes screenshots, videos and violations.json in the background, in order."""

    def __init__(self, recorder: EvidenceRecorder):
        super().__init__(daemon=True, name="EvidenceWriter")
        self.recorder = recorder
        self.tasks: "queue.Queue[Optional[Tuple]]" = queue.Queue()
        self.errors: List[str] = []

    def save_screenshot(self, path: Path, image, record) -> None:
        self.tasks.put(("screenshot", path, image, record))

    def save_video(self, recording: _Recording, truncated: bool) -> None:
        self.tasks.put(("video", recording, truncated))

    def save_json(self) -> None:
        self.tasks.put(("json",))

    def stop(self, timeout: float) -> None:
        self.tasks.put(None)
        self.join(timeout)

    def run(self) -> None:
        while True:
            task = self.tasks.get()
            if task is None:
                return
            try:
                getattr(self, "_" + task[0])(*task[1:])
            except Exception as exc:   # evidence problems must never stop the exam
                self.errors.append(f"{task[0]}: {exc}")
                traceback.print_exc()

    def _screenshot(self, path: Path, image, record) -> None:
        quality = self.recorder.settings.evidence_jpeg_quality
        ok = cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            with self.recorder._lock:
                record["screenshot_status"] = "failed"

    def _video(self, recording: _Recording, truncated: bool) -> None:
        record, frames = recording.record, recording.frames
        status: Dict[str, Any] = {"video_status": "failed", "video_frames": len(frames)}
        if frames:
            first, last = frames[0][0], frames[-1][0]
            span = max(last - first, 1e-3)
            fps = min(30.0, max(1.0, (len(frames) - 1) / span)) if len(frames) > 1 else 1.0
            height, width = frames[0][1].shape[:2]
            writer = None
            for codec, backend in _VIDEO_CODECS:     # H.264 via Windows, else MPEG-4
                writer = cv2.VideoWriter(str(recording.video_path), backend,
                                         cv2.VideoWriter_fourcc(*codec), fps, (width, height))
                if writer.isOpened():
                    codec = "h264" if codec == "avc1" else codec
                    break
                writer.release()
                writer = None
            if writer is not None:
                try:
                    for _, frame in frames:
                        writer.write(frame)
                finally:
                    writer.release()
                status.update(video_status="saved", video_codec=codec,
                              video_fps=round(fps, 2),
                              video_seconds=round(span + 1.0 / fps, 2),
                              seconds_before=round(max(0.0, recording.trigger_at - first), 2),
                              seconds_after=round(max(0.0, last - recording.trigger_at), 2))
                if truncated:
                    status["video_note"] = "truncated: the exam ended before the clip was complete"
        else:
            status["video_note"] = "no frames were available"
        with self.recorder._lock:
            record.update(status)
        recording.frames = []
        if status["video_status"] == "saved":
            self.recorder.saved += 1
        self._json()

    def _json(self) -> None:
        recorder = self.recorder
        data = recorder.snapshot()
        temp = recorder.json_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(recorder.json_path)                  # atomic: never a half-written file


class EvidenceEventLogger(EventLogger):
    """The existing event logger (same CSV rows); every row is also offered to the
    evidence recorder, which acts only on registered violations."""

    def __init__(self, path: Path, session_id: str, recorder: Optional[EvidenceRecorder],
                 echo: bool = True,
                 listener: Optional[Callable[[Dict[str, str], Optional[Dict[str, Any]]], None]] = None):
        self.recorder = recorder
        # Optional: told about every row and its evidence record (None if the row is not
        # a violation or evidence is off). Used by the FastAPI server to push warnings.
        self.listener = listener
        super().__init__(path, session_id=session_id, echo=echo)

    def log(self, event_type: EventType, details: str = "", result: str = "",
            score: Optional[float] = None, phase: str = "") -> Dict[str, str]:
        row = super().log(event_type, details, result, score, phase)
        record = None
        if self.recorder is not None:
            try:
                record = self.recorder.on_event(row)
            except Exception:              # evidence problems must never stop the exam
                traceback.print_exc()
        if self.listener is not None:
            try:
                self.listener(row, record)
            except Exception:              # a listener problem must never stop the exam
                traceback.print_exc()
        return row
