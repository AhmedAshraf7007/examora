"""
frames.py
=========
Shared frame distribution for the during-exam detection modules (moved
unchanged from behaviour.py when the modules were separated).

Main thread (app.py)                       One thread PER model (independent)
--------------------                       -----------------------------------
camera.read()  (the one existing webcam)   loads its own model once
LatestFrame.put(frame)  ----------------->  takes the newest frame it has not seen,
                                            at most every `interval` seconds
module.process()  <----------------------  posts (frame time, result)

* No second camera: every module receives the frames the camera loop already read.
* Frames are skipped, never queued, so a slow model cannot make the preview lag.
* A model that fails to load or crashes stops only its own thread.
* No frame is ever written to disk.
"""

import queue
import threading
import time
import traceback
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class SharedFrame:
    image: object        # BGR image, a private copy (never modified)
    seq: int
    timestamp: float     # time.monotonic() when captured


class LatestFrame:
    """Single-slot hand-over of the newest camera frame to the analyser threads."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame: Optional[SharedFrame] = None
        self._seq = 0
        self.wanted = False      # set while any analyser is active; skips the copy otherwise

    def put(self, image, now: float) -> None:
        if not self.wanted:
            return
        with self._cond:
            self._seq += 1
            self._frame = SharedFrame(image.copy(), self._seq, now)
            self._cond.notify_all()

    def wait_newer(self, seq: int, timeout: float) -> Optional[SharedFrame]:
        with self._cond:
            if self._frame is None or self._frame.seq <= seq:
                self._cond.wait(timeout)
            frame = self._frame
            return frame if frame is not None and frame.seq > seq else None


class AnalyserThread(threading.Thread):
    """
    Background loop for ONE model (anything with load(), available, state, error
    and analyse(image, timestamp)). Skips frames instead of queueing them, so a
    slow model can never make the preview lag.
    """

    def __init__(self, name: str, model, frames: LatestFrame, interval: float,
                 stop_event: threading.Event):
        super().__init__(daemon=True, name=name)
        self.model = model
        self.frames = frames
        self.interval = interval
        self.stop_event = stop_event
        self.active = threading.Event()
        self.loaded = threading.Event()
        self.results: "queue.Queue[Tuple[float, object]]" = queue.Queue()
        self.inference_ms = 0.0
        self.errors = 0

    def run(self) -> None:
        try:
            self.model.load()
        except Exception as exc:  # a broken model must not take the exam down
            self.model.available, self.model.state = False, "FAILED"
            self.model.error = f"unexpected load error: {exc}"
        finally:
            self.loaded.set()
        if not self.model.available:
            return
        last_seq, next_at = 0, 0.0
        while not self.stop_event.is_set():
            if not self.active.wait(0.25):
                continue
            wait = next_at - time.monotonic()
            if wait > 0 and self.stop_event.wait(wait):
                break
            frame = self.frames.wait_newer(last_seq, 0.25)
            if frame is None:
                continue
            last_seq = frame.seq
            next_at = time.monotonic() + self.interval
            started = time.perf_counter()
            try:
                result = self.model.analyse(frame.image, frame.timestamp)
            except Exception:
                self.errors += 1
                if self.errors <= 3:
                    traceback.print_exc()
                continue
            self.inference_ms = (time.perf_counter() - started) * 1000.0
            if self.active.is_set():
                self.results.put((frame.timestamp, result))

    def drain(self) -> List[Tuple[float, object]]:
        items = []
        while True:
            try:
                items.append(self.results.get_nowait())
            except queue.Empty:
                return items
