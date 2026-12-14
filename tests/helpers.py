"""Shared fakes for the unit tests (no webcam, no model downloads)."""

import shutil
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examora.detection import FaceObservation, FrameAnalysis  # noqa: E402
from examora.worker import JobResult  # noqa: E402


def landmarks_for_yaw(yaw: float, eye_distance: float = 60.0) -> np.ndarray:
    """5 landmarks whose estimate_yaw_ratio() equals `yaw` (upright face)."""
    right_eye = (100.0, 100.0)
    left_eye = (100.0 + eye_distance, 100.0)
    nose = (100.0 + eye_distance / 2 + yaw * eye_distance, 130.0)
    return np.array([right_eye, left_eye, nose, (110.0, 160.0), (150.0, 160.0)])


def make_analysis(faces: int = 1, usable: bool = True, yaw=0.0, valid: bool = True) -> FrameAnalysis:
    observations = []
    for i in range(faces):
        landmarks = landmarks_for_yaw(yaw) if (yaw is not None and i == 0) else None
        observations.append(FaceObservation((50 + 200 * i, 50, 150, 150), 0.95, landmarks))
    return FrameAnalysis(faces=observations, valid=valid,
                         usable=usable and faces == 1 and valid,
                         issue=None)


class FakeModel:
    def __init__(self, available: bool = True, error: str = "", error_kind: str = ""):
        self.available = available
        self.state = "READY" if available else "FAILED"
        self.error = error
        self.error_kind = error_kind


class FakeWorker:
    """Stands in for VerificationWorker: records submissions, returns scripted results."""

    def __init__(self, identity_ok: bool = True, pad_ok: bool = True, loading: bool = False,
                 identity_error: str = "", identity_error_kind: str = ""):
        self.loading = loading
        self.busy = False
        self.identity = FakeModel(identity_ok, identity_error, identity_error_kind)
        self.liveness = FakeModel(pad_ok, "" if pad_ok else "weights missing")
        self.submitted = []
        self._results = deque()

    def submit(self, job) -> bool:
        if self.loading or self.busy:
            return False
        self.busy = True
        self.submitted.append(job)
        return True

    def poll(self):
        return self._results.popleft() if self._results else None

    def complete(self, liveness=None, identity=None) -> None:
        """Finish the most recent job with the given result."""
        job = self.submitted[-1]
        self.busy = False
        self._results.append(JobResult(job, liveness=liveness, identity=identity))


class TempDirMixin:
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="examora-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        super().tearDown()
