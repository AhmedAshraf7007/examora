"""
worker.py
=========
The single background thread that runs every expensive model call, so the
webcam preview never freezes.

* Loads ArcFace (required) and the passive PAD model (optional) once.
* Executes one job at a time from a one-slot queue: two verification jobs can
  never overlap. `submit()` returns False while a job is running.
* Each job gathers its own frames from the FrameStore, always captured after
  the job's `fresh_after` time and never reused between attempts.
"""

import queue
import threading
import time
import traceback
from dataclasses import dataclass
from typing import List, Optional

from .camera import CapturedFrame, FrameStore
from .config import Settings
from .identity import (IdentityAttempt, IdentityOutcome, IdentityStatus, IdentityVerifier,
                       decide_identity)
from .liveness import LivenessResult, LivenessStatus, PassiveLivenessChecker

LIVENESS_JOB = "LIVENESS"
IDENTITY_JOB = "IDENTITY"


@dataclass
class Job:
    kind: str            # LIVENESS_JOB or IDENTITY_JOB
    run_id: int          # which VerificationRun asked for it
    fresh_after: float   # frames must be captured at/after this monotonic time


@dataclass
class JobResult:
    job: Job
    liveness: Optional[LivenessResult] = None
    identity: Optional[IdentityOutcome] = None


class VerificationWorker(threading.Thread):
    def __init__(self, settings: Settings, frames: FrameStore, stop_event: threading.Event,
                 identity: Optional[IdentityVerifier] = None,
                 liveness: Optional[PassiveLivenessChecker] = None):
        super().__init__(daemon=True, name="VerificationWorker")
        self.settings = settings
        self.frames = frames
        self.stop_event = stop_event
        self.identity = identity or IdentityVerifier(settings)
        self.liveness = liveness or PassiveLivenessChecker(settings)
        self._jobs: "queue.Queue[Job]" = queue.Queue(maxsize=1)
        self._results: "queue.Queue[JobResult]" = queue.Queue()
        self._lock = threading.Lock()
        self._busy = False
        self._loading = True
        self.jobs_started = 0
        self.max_concurrent_jobs = 0   # for tests: must never exceed 1
        self._running_jobs = 0

    # ---- thread-safe accessors used by the main thread -------------------------
    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(self, job: Job) -> bool:
        """Queue a job. False if models are still loading or another job is running."""
        with self._lock:
            if self._loading or self._busy:
                return False
            self._busy = True
        self._jobs.put_nowait(job)
        return True

    def poll(self) -> Optional[JobResult]:
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None

    # ---- thread body ---------------------------------------------------------------
    def run(self) -> None:
        try:
            self.identity.load()
            if self.settings.pad_enabled:
                self.liveness.load()
        finally:
            with self._lock:
                self._loading = False
        while not self.stop_event.is_set():
            try:
                job = self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            with self._lock:
                self._running_jobs += 1
                self.jobs_started += 1
                self.max_concurrent_jobs = max(self.max_concurrent_jobs, self._running_jobs)
            try:
                result = self._execute(job)
            except Exception as exc:  # never let the worker die silently
                traceback.print_exc()
                result = self._error_result(job, f"unexpected worker error: {exc}")
            with self._lock:
                self._running_jobs -= 1
            if result is not None:
                self._results.put(result)
            with self._lock:
                self._busy = False

    def _execute(self, job: Job) -> Optional[JobResult]:
        if job.kind == LIVENESS_JOB:
            return self._run_liveness(job)
        if job.kind == IDENTITY_JOB:
            return self._run_identity(job)
        return self._error_result(job, f"unknown job kind {job.kind!r}")

    @staticmethod
    def _error_result(job: Job, message: str) -> JobResult:
        if job.kind == LIVENESS_JOB:
            return JobResult(job, liveness=LivenessResult(LivenessStatus.UNAVAILABLE, None, message))
        attempt = IdentityAttempt(1, IdentityStatus.ERROR, "TECHNICAL_ERROR", detail=message)
        return JobResult(job, identity=IdentityOutcome(IdentityStatus.ERROR, "TECHNICAL_ERROR",
                                                       message, [attempt]))

    # ---- frames ------------------------------------------------------------------
    def _collect_frames(self, count: int, fresh_after: float) -> List[CapturedFrame]:
        collected: List[CapturedFrame] = []
        last_seq = 0
        for i in range(count):
            if i > 0 and self.stop_event.wait(self.settings.pad_frame_gap_seconds):
                break
            frame = self.frames.wait_for_usable(
                after=fresh_after, min_seq=last_seq,
                timeout=self.settings.capture_timeout_seconds, stop_event=self.stop_event)
            if frame is None:
                break
            collected.append(frame)
            last_seq = frame.seq
        return collected

    # ---- jobs --------------------------------------------------------------------
    def _run_liveness(self, job: Job) -> Optional[JobResult]:
        if not self.liveness.available:
            return JobResult(job, liveness=self.liveness.assess([]))
        frames = self._collect_frames(self.settings.pad_frames, job.fresh_after)
        if self.stop_event.is_set():
            return None
        if not frames:
            return JobResult(job, liveness=LivenessResult(
                LivenessStatus.UNAVAILABLE, None,
                f"no clear single-face frame within {self.settings.capture_timeout_seconds:.0f}s"))
        result = self.liveness.assess(frames)
        if len(frames) < self.settings.pad_frames:
            result.detail += f" (only {len(frames)}/{self.settings.pad_frames} frames captured)"
        return JobResult(job, liveness=result)

    def _run_identity(self, job: Job) -> Optional[JobResult]:
        """
        Attempt 1 uses the latest usable frame (if fresh enough). Each retry waits
        retry_delay_seconds and then uses a brand-new frame never used before.
        """
        s = self.settings
        total = 1 + s.mismatch_retries
        attempts: List[IdentityAttempt] = []
        last_seq = 0
        for i in range(total):
            if i > 0 and self.stop_event.wait(s.retry_delay_seconds):
                return None
            captured = None
            if i == 0:
                captured = self.frames.get_recent_usable(s.latest_frame_max_age_seconds,
                                                         after=job.fresh_after)
            if captured is None:
                # Retries (and a stale first frame) wait for a frame captured from now on.
                after = max(job.fresh_after, time.monotonic())
                captured = self.frames.wait_for_usable(after=after, min_seq=last_seq,
                                                       timeout=s.capture_timeout_seconds,
                                                       stop_event=self.stop_event)
            if captured is None:
                if self.stop_event.is_set():
                    return None
                attempts.append(IdentityAttempt(
                    i + 1, IdentityStatus.ERROR, "NO_USABLE_FRAME",
                    detail=f"no clear single-face frame within {s.capture_timeout_seconds:.0f}s"))
                break  # student away / poor image: stop retrying now
            last_seq = captured.seq
            attempt = self.identity.compare(captured.image, i + 1)
            attempts.append(attempt)
            if attempt.status is IdentityStatus.MATCH:
                break
        return JobResult(job, identity=decide_identity(attempts, total,
                                                       s.confirmed_mismatches_required))
