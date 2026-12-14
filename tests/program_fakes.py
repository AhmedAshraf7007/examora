"""
Fakes for running Program 1 / Program 2 end to end without a webcam or models:
a camera, a face detector, a model worker (scripted PAD / ArcFace answers), a GUI
that presses keys on cue, and phone / eye-tracking models.
"""

import queue
import time

import cv2
import numpy as np

from tests.helpers import landmarks_for_yaw

from examora.detection import FaceObservation, FrameAnalysis
from examora.gaze import GazeFeatures
from examora.identity import IdentityAttempt, IdentityOutcome, IdentityStatus, decide_identity
from examora.liveness import LivenessResult, LivenessStatus
from examora.phone import PhoneDetection
from examora.worker import LIVENESS_JOB, JobResult

FRAME = np.full((480, 640, 3), 90, np.uint8)
LIVE, SPOOF = LivenessStatus.LIVE, LivenessStatus.SPOOF
MATCH, MISMATCH = IdentityStatus.MATCH, IdentityStatus.MISMATCH


class FakeCamera:
    instances = []

    def __init__(self, settings):
        self.opened = self.released = False
        self.reads = 0
        self.failed = False
        FakeCamera.instances.append(self)

    def open(self):
        self.opened = True
        return True

    def read(self):
        assert self.opened and not self.released, "frame read from a closed camera"
        self.reads += 1
        time.sleep(0.005)
        return True, FRAME.copy()

    def release(self):
        self.released = True


def make_detector(faces=1, moves=True):
    """One face that periodically turns LEFT (+0.3) and back, or `faces` faces."""
    class FakeDetector:
        backend, warning, landmarks_available = "fake", "", True

        def __init__(self, settings):
            self.calls = 0

        def analyze(self, frame):
            self.calls += 1
            yaw = 0.3 if moves and self.calls % 16 >= 10 else 0.0
            observations = [FaceObservation((240 + 200 * i, 160, 160, 160), 0.95,
                                            landmarks_for_yaw(yaw) if i == 0 else None)
                            for i in range(faces)]
            return FrameAnalysis(faces=observations, usable=faces == 1)

    return FakeDetector


class _Model:
    available, state, error, error_kind = True, "READY", "", ""
    MODEL_DESCRIPTION = "fake"


class ScriptedWorker:
    """Answers each job at once: PAD from `pad_script`, ArcFace from `identity_script`
    (defaults LIVE / MATCH)."""
    pad_script, identity_script, instances = [], [], []

    def __init__(self, settings, frames, stop_event):
        self.loading, self.busy = False, False
        self.identity, self.liveness = _Model(), _Model()
        self.jobs, self.started, self.joined = [], False, False
        self._results = queue.Queue()
        ScriptedWorker.instances.append(self)

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.joined = True

    def submit(self, job):
        self.jobs.append(job)
        if job.kind == LIVENESS_JOB:
            status = ScriptedWorker.pad_script.pop(0) if ScriptedWorker.pad_script else LIVE
            self._results.put(JobResult(job, liveness=LivenessResult(status, 0.97, "fake")))
        else:
            status = ScriptedWorker.identity_script.pop(0) if ScriptedWorker.identity_script else MATCH
            attempts = [IdentityAttempt(n, status, status.value, 0.2 if status is MATCH else 0.9,
                                        0.68) for n in (1, 2, 3)]
            outcome = (IdentityOutcome(MATCH, "OK", "fake match", attempts[:1])
                       if status is MATCH else decide_identity(attempts, 3, 2))
            self._results.put(JobResult(job, identity=outcome))
        return True

    def poll(self):
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None


class FakeGui:
    """Replaces the cv2 window functions. `keys(gui)` returns a key to press (or None)."""
    WND_PROP_VISIBLE = cv2.WND_PROP_VISIBLE
    error = cv2.error

    def __init__(self, keys=None, time_limit=30.0):
        self.keys = keys or (lambda gui: None)
        self.deadline = time.monotonic() + time_limit
        self.shown = 0
        self.destroyed = False
        self.pressed = []

    def namedWindow(self, *a):
        pass

    def imshow(self, name, image):
        assert image.shape == FRAME.shape
        self.shown += 1

    def getWindowProperty(self, *a):
        return 1

    def destroyAllWindows(self):
        self.destroyed = True

    def waitKey(self, delay):
        if time.monotonic() > self.deadline:
            return ord("q")
        key = self.keys(self)
        if key:
            self.pressed.append(key)
            return ord(key)
        return -1


class FakeAnalyser:
    """Stands in for PhoneDetector / GazeEstimator inside their real threads."""
    MODEL_DESCRIPTION = "fake"
    instances = []

    def __init__(self, result):
        self.result, self.calls, self.closed = result, 0, False
        self.available, self.state, self.error = False, "NOT_LOADED", ""
        FakeAnalyser.instances.append(self)

    def load(self):
        self.available, self.state = True, "READY"
        return True

    def analyse(self, image, timestamp):
        self.calls += 1
        return self.result

    def close(self):
        self.closed = True


PHONE = [PhoneDetection((300, 200, 60, 110), 0.82)]
LOOKING = GazeFeatures(True, head_yaw=0.0, iris_h=0.0, head_pitch=0.6, eye_v=0.0)


def reset():
    FakeCamera.instances = []
    ScriptedWorker.instances = []
    ScriptedWorker.pad_script = []
    ScriptedWorker.identity_script = []
    FakeAnalyser.instances = []
