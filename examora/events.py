"""
events.py
=========
Thread-safe CSV event log with one documented schema.

Columns
-------
  timestamp    local time, ISO 8601 with seconds (2026-10-24T21:30:05)
  session_id   identifies one run of the application ("legacy" for migrated rows)
  event_type   one of EventType below
  category     INFO | CHECK | INCIDENT | TECHNICAL (derived from event_type)
  phase        PRE_EXAM | MONITORING | (empty for session-level events)
  result       short machine-readable result, e.g. PASSED, MISMATCH, UNCERTAIN
  score        numeric value where meaningful (live probability, face distance)
  details      free text for humans

Categories
----------
  INFO       normal life-cycle events (session started, face returned, ...)
  CHECK      the result of a verification step (liveness, challenge, identity)
  INCIDENT   something a human proctor should review. An incident is NOT proof of
             misconduct; the system never terminates the exam on its own.
  TECHNICAL  a failure of the system itself (camera, model, missing file). A
             technical failure is never reported as an identity mismatch.
"""

import csv
import threading
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional


class Category:
    INFO = "INFO"
    CHECK = "CHECK"
    INCIDENT = "INCIDENT"
    TECHNICAL = "TECHNICAL"


class EventType(str, Enum):
    # Session life cycle
    SESSION_STARTED = "SESSION_STARTED"
    SESSION_ENDED = "SESSION_ENDED"
    MODELS_READY = "MODELS_READY"
    MONITORING_STARTED = "MONITORING_STARTED"
    PROCTOR_RESET = "PROCTOR_RESET"

    # Face presence (logged on state changes only, never per frame)
    FACE_DETECTED = "FACE_DETECTED"
    FACE_MISSING = "FACE_MISSING"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    MULTIPLE_FACES_CLEARED = "MULTIPLE_FACES_CLEARED"

    # Verification runs
    VERIFICATION_STARTED = "VERIFICATION_STARTED"
    VERIFICATION_COMPLETED = "VERIFICATION_COMPLETED"
    VERIFICATION_DELAYED = "VERIFICATION_DELAYED"
    VERIFICATION_MISSED = "VERIFICATION_MISSED"
    EXAM_START_APPROVED = "EXAM_START_APPROVED"
    EXAM_START_BLOCKED = "EXAM_START_BLOCKED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    EXAM_TERMINATED = "EXAM_TERMINATED"

    # Passive liveness (presentation attack detection)
    LIVENESS_PASS = "LIVENESS_PASS"
    LIVENESS_FAIL = "LIVENESS_FAIL"
    LIVENESS_UNCERTAIN = "LIVENESS_UNCERTAIN"
    LIVENESS_UNAVAILABLE = "LIVENESS_UNAVAILABLE"

    # Active head-turn challenge
    CHALLENGE_REQUESTED = "CHALLENGE_REQUESTED"
    CHALLENGE_PASSED = "CHALLENGE_PASSED"
    CHALLENGE_FAILED = "CHALLENGE_FAILED"
    CHALLENGE_UNAVAILABLE = "CHALLENGE_UNAVAILABLE"

    # Identity (ArcFace)
    IDENTITY_MATCH = "IDENTITY_MATCH"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    IDENTITY_ERROR = "IDENTITY_ERROR"

    # Behaviour monitoring (phone detection, eye tracking; state changes only)
    BEHAVIOUR_MODELS_READY = "BEHAVIOUR_MODELS_READY"
    PHONE_DETECTED = "PHONE_DETECTED"
    PHONE_CLEARED = "PHONE_CLEARED"
    GAZE_CALIBRATED = "GAZE_CALIBRATED"
    GAZE_AWAY = "GAZE_AWAY"
    GAZE_RETURNED = "GAZE_RETURNED"

    # Technical problems
    CAMERA_ERROR = "CAMERA_ERROR"
    INVALID_FRAME = "INVALID_FRAME"
    MODEL_INIT_FAILED = "MODEL_INIT_FAILED"
    REFERENCE_IMAGE_ERROR = "REFERENCE_IMAGE_ERROR"
    CONFIG_ERROR = "CONFIG_ERROR"
    DETECTOR_FALLBACK = "DETECTOR_FALLBACK"

    # Migrated rows whose original event has no equivalent
    LEGACY_EVENT = "LEGACY_EVENT"


EVENT_CATEGORIES: Dict[EventType, str] = {
    EventType.SESSION_STARTED: Category.INFO,
    EventType.SESSION_ENDED: Category.INFO,
    EventType.MODELS_READY: Category.INFO,
    EventType.MONITORING_STARTED: Category.INFO,
    EventType.PROCTOR_RESET: Category.INFO,
    EventType.FACE_DETECTED: Category.INFO,
    EventType.FACE_MISSING: Category.INCIDENT,
    EventType.MULTIPLE_FACES: Category.INCIDENT,
    EventType.MULTIPLE_FACES_CLEARED: Category.INFO,
    EventType.VERIFICATION_STARTED: Category.CHECK,
    EventType.VERIFICATION_COMPLETED: Category.CHECK,
    EventType.VERIFICATION_DELAYED: Category.TECHNICAL,
    EventType.VERIFICATION_MISSED: Category.INCIDENT,
    EventType.EXAM_START_APPROVED: Category.CHECK,
    EventType.EXAM_START_BLOCKED: Category.CHECK,
    EventType.REVIEW_REQUIRED: Category.INCIDENT,
    EventType.EXAM_TERMINATED: Category.INCIDENT,
    EventType.LIVENESS_PASS: Category.CHECK,
    EventType.LIVENESS_FAIL: Category.CHECK,
    EventType.LIVENESS_UNCERTAIN: Category.CHECK,
    EventType.LIVENESS_UNAVAILABLE: Category.TECHNICAL,
    EventType.CHALLENGE_REQUESTED: Category.CHECK,
    EventType.CHALLENGE_PASSED: Category.CHECK,
    EventType.CHALLENGE_FAILED: Category.CHECK,
    EventType.CHALLENGE_UNAVAILABLE: Category.TECHNICAL,
    EventType.IDENTITY_MATCH: Category.CHECK,
    EventType.IDENTITY_MISMATCH: Category.CHECK,
    EventType.IDENTITY_ERROR: Category.TECHNICAL,
    EventType.BEHAVIOUR_MODELS_READY: Category.INFO,
    EventType.PHONE_DETECTED: Category.INCIDENT,
    EventType.PHONE_CLEARED: Category.INFO,
    EventType.GAZE_CALIBRATED: Category.INFO,
    EventType.GAZE_AWAY: Category.INCIDENT,
    EventType.GAZE_RETURNED: Category.INFO,
    EventType.CAMERA_ERROR: Category.TECHNICAL,
    EventType.INVALID_FRAME: Category.TECHNICAL,
    EventType.MODEL_INIT_FAILED: Category.TECHNICAL,
    EventType.REFERENCE_IMAGE_ERROR: Category.TECHNICAL,
    EventType.CONFIG_ERROR: Category.TECHNICAL,
    EventType.DETECTOR_FALLBACK: Category.TECHNICAL,
    EventType.LEGACY_EVENT: Category.INFO,
}

FIELDS = ["timestamp", "session_id", "event_type", "category", "phase",
          "result", "score", "details"]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _format_score(score: Optional[float]) -> str:
    return "" if score is None else f"{score:.4f}"


# =============================================================================
# LOGGER
# =============================================================================


class EventLogger:
    """
    Appends rows to a CSV file using the schema above.

    If the target file exists but has a different header, it is renamed to
    `<name>.schema-mismatch-<timestamp>.csv` (never deleted) and a fresh file is
    started, so two schemas are never mixed in one file.
    """

    def __init__(self, path: Path, session_id: Optional[str] = None, echo: bool = True):
        self.path = Path(path)
        self.session_id = session_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.echo = echo
        self.write_errors = 0
        self.last_row: Optional[Dict[str, str]] = None
        self._lock = threading.Lock()
        self._prepare_file()

    def _prepare_file(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size > 0:
                with open(self.path, newline="", encoding="utf-8") as f:
                    header = next(csv.reader(f), [])
                if header == FIELDS:
                    return
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                moved = self.path.with_name(f"{self.path.stem}.schema-mismatch-{stamp}.csv")
                self.path.rename(moved)
                print(f"[WARNING] {self.path.name} had a different header; kept as {moved.name}")
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)
        except OSError as exc:
            self.write_errors += 1
            print(f"[WARNING] Cannot prepare log file {self.path}: {exc}")

    def log(self, event_type: EventType, details: str = "", result: str = "",
            score: Optional[float] = None, phase: str = "") -> Dict[str, str]:
        event_type = EventType(event_type)
        row = {
            "timestamp": _now_iso(),
            "session_id": self.session_id,
            "event_type": event_type.value,
            "category": EVENT_CATEGORIES[event_type],
            "phase": phase,
            "result": result,
            "score": _format_score(score),
            "details": details,
        }
        with self._lock:
            try:
                with open(self.path, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            except OSError as exc:  # e.g. the CSV is open in Excel
                self.write_errors += 1
                print(f"[WARNING] Could not write to {self.path.name}: {exc}")
            self.last_row = row
        if self.echo:
            extra = " ".join(v for v in (row["result"], row["score"], details) if v)
            print(f"[{row['timestamp']}] {row['category']:<9} {row['event_type']} {extra}")
        return row


def read_events(path: Path) -> List[Dict[str, str]]:
    """Read a log written by EventLogger (used by tests and for quick inspection)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# =============================================================================
# LEGACY LOG MIGRATION (exam_violations.csv written by the old scripts)
# =============================================================================

# Old 3-column format: Timestamp,Event,Details (exam_version.py and earlier)
_LEGACY_SIMPLE = {
    "No face detected": EventType.FACE_MISSING,
    "Face temporarily missing": EventType.FACE_MISSING,
    "Multiple faces detected": EventType.MULTIPLE_FACES,
    "Identity mismatch": EventType.IDENTITY_MISMATCH,
    "Identity verified": EventType.IDENTITY_MATCH,
    "Identity check unavailable": EventType.IDENTITY_ERROR,
    "Monitoring stopped": EventType.SESSION_ENDED,
}

# 5-column format: timestamp,event_type,category,verification_result,details (claude_webcam.py)
_LEGACY_TYPED = {
    "SESSION_STARTED": EventType.SESSION_STARTED,
    "MONITORING_STARTED": EventType.MONITORING_STARTED,
    "MONITORING_STOPPED": EventType.SESSION_ENDED,
    "NO_FACE_PERSISTENT": EventType.FACE_MISSING,
    "FACE_RETURNED": EventType.FACE_DETECTED,
    "MULTIPLE_FACES_PERSISTENT": EventType.MULTIPLE_FACES,
    "MULTIPLE_FACES_CLEARED": EventType.MULTIPLE_FACES_CLEARED,
    "IDENTITY_MISMATCH_CONFIRMED": EventType.IDENTITY_MISMATCH,
    "IDENTITY_CHECK_UNAVAILABLE": EventType.IDENTITY_ERROR,
    "CAMERA_ERROR": EventType.CAMERA_ERROR,
    "SETUP_ERROR": EventType.MODEL_INIT_FAILED,
    "VERIFICATION_DELAYED": EventType.VERIFICATION_DELAYED,
}
_LEGACY_VERIFICATION_RESULT = {
    "VERIFIED": EventType.IDENTITY_MATCH,
    "MISMATCH": EventType.IDENTITY_MISMATCH,
    "UNAVAILABLE": EventType.IDENTITY_ERROR,
}


def _normalise_timestamp(value: str) -> str:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), fmt).isoformat(timespec="seconds")
        except ValueError:
            pass
    return value.strip()


def convert_legacy_rows(rows: Iterable[List[str]]) -> List[Dict[str, str]]:
    """Convert rows of the old mixed-format log into the current schema."""
    converted = []
    for row in rows:
        if not row or not any(cell.strip() for cell in row):
            continue
        if row[0].strip().lower() == "timestamp":  # a header line
            continue
        result, details = "", ""
        if len(row) >= 5:
            original = row[1].strip()
            result = row[3].strip()
            details = ",".join(row[4:]).strip()
            if original in ("INITIAL_VERIFICATION", "PERIODIC_VERIFICATION"):
                event = _LEGACY_VERIFICATION_RESULT.get(result, EventType.LEGACY_EVENT)
            else:
                event = _LEGACY_TYPED.get(original, EventType.LEGACY_EVENT)
        else:
            original = row[1].strip() if len(row) > 1 else ""
            details = ",".join(row[2:]).strip()
            event = _LEGACY_SIMPLE.get(original, EventType.LEGACY_EVENT)
        converted.append({
            "timestamp": _normalise_timestamp(row[0]),
            "session_id": "legacy",
            "event_type": event.value,
            "category": EVENT_CATEGORIES[event],
            "phase": "",
            "result": result,
            "score": "",
            "details": f"[legacy: {original}] {details}".strip(),
        })
    return converted


def migrate_legacy_log(source: Path, destination: Path) -> int:
    """
    Write a converted copy of `source` to `destination` (the source is only read).
    Refuses to overwrite an existing destination. Returns the number of rows.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; not overwriting")
    with open(source, newline="", encoding="utf-8") as f:
        rows = convert_legacy_rows(csv.reader(f))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
