"""VerificationWorker with a real FrameStore and thread, but fake models."""

import threading
import time
import unittest

import numpy as np

from tests.helpers import PROJECT_ROOT  # noqa: F401

from examora.camera import FrameStore
from examora.config import DEFAULT_SETTINGS
from examora.identity import IdentityAttempt, IdentityStatus
from examora.liveness import LivenessResult, LivenessStatus
from examora.worker import IDENTITY_JOB, LIVENESS_JOB, Job, VerificationWorker

SETTINGS = DEFAULT_SETTINGS.with_overrides(
    retry_delay_seconds=0.05, capture_timeout_seconds=0.5, pad_frame_gap_seconds=0.01)


class FakeIdentity:
    def __init__(self, status=IdentityStatus.MISMATCH, delay=0.0):
        self.available, self.state, self.error, self.error_kind = True, "READY", "", ""
        self.status, self.delay = status, delay
        self.seen_frames = []

    def load(self):
        return True

    def compare(self, image, number=1):
        self.seen_frames.append(int(image[0, 0, 0]))   # frame number encoded in the pixels
        time.sleep(self.delay)
        return IdentityAttempt(number, self.status, self.status.value, 0.9, 0.68)


class FakeLiveness:
    available, state, error = True, "READY", ""

    def __init__(self):
        self.frames_scored = []

    def load(self):
        return True

    def assess(self, frames):
        self.frames_scored.append([f.seq for f in frames])
        if not frames:
            return LivenessResult(LivenessStatus.UNAVAILABLE, None, "none")
        return LivenessResult(LivenessStatus.LIVE, 0.9, "ok", len(frames))


class Publisher(threading.Thread):
    """Publishes a new usable frame every 10 ms, like the main loop would."""

    def __init__(self, store):
        super().__init__(daemon=True)
        self.store, self.stop = store, threading.Event()

    def run(self):
        n = 0
        while not self.stop.is_set():
            n = (n + 1) % 250
            self.store.publish(np.full((48, 64, 3), n, np.uint8), (5, 5, 30, 30))
            time.sleep(0.01)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.store = FrameStore()
        self.stop = threading.Event()
        self.identity, self.liveness = FakeIdentity(), FakeLiveness()
        self.worker = VerificationWorker(SETTINGS, self.store, self.stop,
                                         self.identity, self.liveness)
        self.publisher = Publisher(self.store)

    def tearDown(self):
        self.stop.set()
        self.publisher.stop.set()
        if self.worker.is_alive():
            self.worker.join(timeout=2)

    def wait_result(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.worker.poll()
            if result is not None:
                return result
            time.sleep(0.01)
        self.fail("worker produced no result")

    def start(self, publish=True):
        if publish:
            self.publisher.start()
        self.worker.start()
        while self.worker.loading:
            time.sleep(0.01)

    def test_confirmed_mismatch_uses_distinct_fresh_frames(self):
        self.start()
        self.assertTrue(self.worker.submit(Job(IDENTITY_JOB, 1, time.monotonic())))
        result = self.wait_result()
        self.assertIs(result.identity.status, IdentityStatus.MISMATCH)
        self.assertEqual(len(self.identity.seen_frames), 3)
        self.assertEqual(len(set(self.identity.seen_frames)), 3, "every attempt needs a new frame")

    def test_match_stops_retrying(self):
        self.identity.status = IdentityStatus.MATCH
        self.start()
        self.worker.submit(Job(IDENTITY_JOB, 1, time.monotonic()))
        self.assertIs(self.wait_result().identity.status, IdentityStatus.MATCH)
        self.assertEqual(len(self.identity.seen_frames), 1)

    def test_no_frames_gives_error_not_mismatch(self):
        self.start(publish=False)
        self.worker.submit(Job(IDENTITY_JOB, 1, time.monotonic()))
        result = self.wait_result()
        self.assertIs(result.identity.status, IdentityStatus.ERROR)
        self.assertEqual(result.identity.reason, "NO_USABLE_FRAME")

    def test_liveness_job_collects_distinct_frames(self):
        self.start()
        self.worker.submit(Job(LIVENESS_JOB, 1, time.monotonic()))
        result = self.wait_result()
        self.assertIs(result.liveness.status, LivenessStatus.LIVE)
        seqs = self.liveness.frames_scored[0]
        self.assertEqual(len(seqs), SETTINGS.pad_frames)
        self.assertEqual(len(set(seqs)), len(seqs))

    def test_liveness_without_frames_is_unavailable(self):
        self.start(publish=False)
        self.worker.submit(Job(LIVENESS_JOB, 1, time.monotonic()))
        self.assertIs(self.wait_result().liveness.status, LivenessStatus.UNAVAILABLE)

    def test_only_one_job_at_a_time(self):
        self.identity.delay = 0.05
        self.start()
        self.assertTrue(self.worker.submit(Job(IDENTITY_JOB, 1, time.monotonic())))
        self.assertFalse(self.worker.submit(Job(IDENTITY_JOB, 2, time.monotonic())))
        self.wait_result()
        self.assertTrue(self.worker.submit(Job(LIVENESS_JOB, 3, time.monotonic())))
        self.wait_result()
        self.assertEqual(self.worker.max_concurrent_jobs, 1)
        self.assertEqual(self.worker.jobs_started, 2)

    def test_submit_refused_while_loading(self):
        self.assertFalse(self.worker.submit(Job(IDENTITY_JOB, 1, 0.0)))


if __name__ == "__main__":
    unittest.main()
