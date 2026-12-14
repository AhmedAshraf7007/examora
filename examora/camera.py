"""
camera.py
=========
Webcam capture and the thread-safe FrameStore that hands fresh frames from the
main (preview) thread to the background verification worker.

* The main thread reads the camera, analyses each frame and calls
  FrameStore.publish().
* The worker asks the FrameStore for usable frames. It can demand a frame that
  was captured AFTER a given moment and that it has not used before, which is
  how every retry and every post-challenge check gets a genuinely fresh frame.
* Frames are copied on publish and never modified afterwards, so there are no
  races on image data.
"""

import os
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2

from .config import Settings
from .detection import Box


class Camera:
    """Thin wrapper around cv2.VideoCapture with friendly error handling."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cap = None
        self.consecutive_failures = 0

    def open(self) -> bool:
        index = self.settings.camera_index
        cap = None
        if os.name == "nt":  # DirectShow opens much faster on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the camera queue short (best effort)
        self._cap = cap
        return True

    def read(self) -> Tuple[bool, Optional[object]]:
        """Return (ok, frame). Counts consecutive failures for the caller."""
        if self._cap is None:
            return False, None
        try:
            ok, frame = self._cap.read()
        except cv2.error:
            ok, frame = False, None
        if not ok or frame is None:
            self.consecutive_failures += 1
            return False, None
        self.consecutive_failures = 0
        return True, frame

    @property
    def failed(self) -> bool:
        return self.consecutive_failures >= self.settings.max_consecutive_read_failures

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


@dataclass
class CapturedFrame:
    image: object                # numpy BGR image (never modified after publishing)
    seq: int                     # increasing frame number
    timestamp: float             # time.monotonic() when captured
    box: Box                     # the single face found by the fast detector


class FrameStore:
    """Holds the most recent USABLE frame (exactly one face, good quality)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._seq = 0
        self._latest_usable: Optional[CapturedFrame] = None

    def publish(self, image, box: Optional[Box], now: Optional[float] = None) -> int:
        """Publish a frame; only frames with a usable face box are stored."""
        with self._cond:
            self._seq += 1
            if box is not None:
                timestamp = time.monotonic() if now is None else now
                self._latest_usable = CapturedFrame(image.copy(), self._seq, timestamp, box)
                self._cond.notify_all()
            return self._seq

    def get_recent_usable(self, max_age: float, after: float = 0.0) -> Optional[CapturedFrame]:
        """Latest usable frame, if it is recent enough and captured after `after`."""
        with self._cond:
            frame = self._latest_usable
            if (frame is not None and frame.timestamp >= after
                    and time.monotonic() - frame.timestamp <= max_age):
                return frame
            return None

    def wait_for_usable(self, after: float, min_seq: int, timeout: float,
                        stop_event: threading.Event) -> Optional[CapturedFrame]:
        """
        Wait for a usable frame captured at or after `after` with a sequence number
        greater than `min_seq` (i.e. never used before). None on timeout / stop.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                frame = self._latest_usable
                if frame is not None and frame.timestamp >= after and frame.seq > min_seq:
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0 or stop_event.is_set():
                    return None
                self._cond.wait(min(remaining, 0.2))
