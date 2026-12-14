"""
Drives the REAL entry point examora.app.main() (real ExamSession, flow, logger,
preview drawing) with fake camera, fake detector, fake model worker and no GUI
window. Proves the mandatory challenge is invoked by the application and that
the exam cannot start without passing it.
"""

import queue
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from tests.helpers import TempDirMixin, landmarks_for_yaw

import examora.app as app
from examora.config import DEFAULT_SETTINGS
from examora.detection import FaceObservation, FrameAnalysis
from examora.events import read_events
from examora.identity import IdentityOutcome, IdentityStatus
from examora.liveness import LivenessResult, LivenessStatus
from examora.worker import IDENTITY_JOB, LIVENESS_JOB, JobResult

FRAME = np.zeros((480, 640, 3), np.uint8)


class FakeCamera:
    def __init__(self, settings):
        self.failed = False

    def open(self):
        return True

    def read(self):
        time.sleep(0.005)
        return True, FRAME.copy()

    def release(self):
        pass


def make_detector(moves: bool):
    class FakeDetector:
        """Frontal face; if `moves`, it periodically turns LEFT (+0.3) and back."""
        backend, warning, landmarks_available = "fake", "", True

        def __init__(self, settings):
            self.calls = 0

        def analyze(self, frame):
            self.calls += 1
            yaw = 0.3 if moves and self.calls % 16 >= 10 else 0.0
            face = FaceObservation((240, 160, 160, 160), 0.95, landmarks_for_yaw(yaw))
            return FrameAnalysis(faces=[face], usable=True)

    return FakeDetector


class _Model:
    available, state, error, error_kind = True, "READY", "", ""


class FakeWorker:
    """Answers every job immediately: PAD from `pad_script` (default LIVE), ArcFace MATCH."""
    jobs = []
    pad_script = []

    def __init__(self, settings, frames, stop_event):
        self.loading, self.busy = False, False
        self.identity, self.liveness = _Model(), _Model()
        self._results = queue.Queue()
        FakeWorker.jobs = []

    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def submit(self, job):
        FakeWorker.jobs.append((job, time.monotonic()))
        if job.kind == LIVENESS_JOB:
            status = FakeWorker.pad_script.pop(0) if FakeWorker.pad_script else LivenessStatus.LIVE
            result = JobResult(job, liveness=LivenessResult(status, 0.97, "fake"))
        else:
            result = JobResult(job, identity=IdentityOutcome(IdentityStatus.MATCH, "OK", "fake"))
        self._results.put(result)
        return True

    def poll(self):
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None


class FakeGui:
    """Replaces the cv2 window functions; presses Q when the run is decided."""

    def __init__(self, log_path, time_limit):
        self.log_path, self.deadline = log_path, time.monotonic() + time_limit

    def __getattr__(self, name):           # everything else: real OpenCV
        return getattr(cv2, name)

    def namedWindow(self, *a):
        pass

    def imshow(self, name, image):
        assert image.shape == FRAME.shape

    def getWindowProperty(self, *a):
        return 1

    def destroyAllWindows(self):
        pass

    def waitKey(self, delay):
        text = self.log_path.read_text(encoding="utf-8") if self.log_path.exists() else ""
        decided = ("EXAM_START_APPROVED" in text or "REVIEW_REQUIRED" in text
                   or "EXAM_START_BLOCKED" in text)
        return ord("q") if decided or time.monotonic() > self.deadline else -1


class EntryPointTests(TempDirMixin, unittest.TestCase):
    def tearDown(self):
        FakeWorker.pad_script = []
        super().tearDown()

    def run_app(self, moves: bool, **overrides):
        log = self.tmp / "events.csv"
        settings = DEFAULT_SETTINGS.with_overrides(
            challenge_directions=("LEFT",), initial_stable_seconds=0.2, **overrides)
        with mock.patch.object(app, "DEFAULT_SETTINGS", settings), \
                mock.patch.object(app, "Camera", FakeCamera), \
                mock.patch.object(app, "FaceDetector", make_detector(moves)), \
                mock.patch.object(app, "VerificationWorker", FakeWorker), \
                mock.patch.object(app, "cv2", FakeGui(log, time_limit=15)):
            code = app.main(["--log-file", str(log)])
        return code, read_events(log), list(FakeWorker.jobs)

    def test_entry_point_runs_mandatory_challenge_before_identity(self):
        code, rows, jobs = self.run_app(moves=True)
        events = [r["event_type"] for r in rows]
        self.assertEqual(code, 0)
        self.assertIn("EXAM_START_APPROVED", events, events)
        order = ["LIVENESS_PASS", "CHALLENGE_REQUESTED", "CHALLENGE_PASSED",
                 "IDENTITY_MATCH", "EXAM_START_APPROVED"]
        positions = [events.index(e) for e in order]
        self.assertEqual(positions, sorted(positions), events)
        requested = rows[events.index("CHALLENGE_REQUESTED")]
        self.assertIn("mandatory first-validation challenge", requested["details"])
        self.assertEqual([j.kind for j, _ in jobs], [LIVENESS_JOB, LIVENESS_JOB, IDENTITY_JOB])
        first_pad, post_pad, identity = (j for j, _ in jobs)
        self.assertGreater(post_pad.fresh_after, first_pad.fresh_after)
        self.assertGreaterEqual(identity.fresh_after, post_pad.fresh_after)
        approved = rows[events.index("EXAM_START_APPROVED")]["details"]
        self.assertIn("challenge=PASSED", approved)

    def test_entry_point_rejects_photo_attack_sequence(self):
        """Replays session 2026-10-24 22:08: PAD UNCERTAIN, challenge passed, PAD LIVE."""
        FakeWorker.pad_script = [LivenessStatus.UNCERTAIN, LivenessStatus.LIVE]
        code, rows, jobs = self.run_app(moves=True)
        events = [r["event_type"] for r in rows]
        self.assertNotIn("EXAM_START_APPROVED", events, events)
        self.assertIn("LIVENESS_UNCERTAIN", events)
        self.assertNotIn("CHALLENGE_REQUESTED", events)
        self.assertNotIn(IDENTITY_JOB, [j.kind for j, _ in jobs])

    def test_entry_point_rejects_spoof(self):
        FakeWorker.pad_script = [LivenessStatus.SPOOF]
        code, rows, jobs = self.run_app(moves=True)
        events = [r["event_type"] for r in rows]
        self.assertIn("LIVENESS_FAIL", events)
        self.assertNotIn("EXAM_START_APPROVED", events)
        blocked = [r for r in rows if r["event_type"] == "EXAM_START_BLOCKED"]
        self.assertEqual(blocked[0]["result"], "FAILED")

    def test_entry_point_blocks_exam_when_head_does_not_move(self):
        code, rows, jobs = self.run_app(moves=False, challenge_timeout_seconds=0.5,
                                        max_pre_exam_attempts=1)
        events = [r["event_type"] for r in rows]
        self.assertEqual(code, 0)
        self.assertNotIn("EXAM_START_APPROVED", events)
        self.assertEqual(events.count("CHALLENGE_FAILED"), 2)
        self.assertIn("REVIEW_REQUIRED", events)
        self.assertNotIn(IDENTITY_JOB, [j.kind for j, _ in jobs])


if __name__ == "__main__":
    unittest.main()
