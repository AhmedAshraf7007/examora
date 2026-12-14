"""
Integration tests of the separated modules (A-E), the proctoring controller and
the shared camera, with fakes (no webcam, no model downloads).
"""

import ast
import random
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.helpers import PROJECT_ROOT, FakeWorker, TempDirMixin, make_analysis

from examora.config import DEFAULT_SETTINGS
from examora.events import EventLogger, read_events
from examora.identity import IdentityOutcome, IdentityStatus
from examora.liveness import LivenessResult, LivenessStatus
from examora.monitor import ExamSession, Phase
from examora.pre_exam_verification import PreExamVerification
from examora.proctoring import (GazeMonitor, LatestFrame, MultipleFaceMonitor,
                                PeriodicValidation, PhoneMonitor, ProctoringController)
from examora.verification_runner import VerificationRunner
from examora.worker import IDENTITY_JOB, LIVENESS_JOB

S = DEFAULT_SETTINGS
LIVE = LivenessResult(LivenessStatus.LIVE, 0.97, "live")
SPOOF = LivenessResult(LivenessStatus.SPOOF, 0.1, "spoof")
MATCH = IdentityOutcome(IdentityStatus.MATCH, "OK", "match")
GOOD = make_analysis()


class LoggingTestBase(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.log_path = self.tmp / "events.csv"
        self.logger = EventLogger(self.log_path, session_id="T", echo=False)
        self.now = 1000.0

    def log(self, event, details="", result="", score=None):
        self.logger.log(event, details, result, score, "TEST")

    def events(self):
        return [r["event_type"] for r in read_events(self.log_path)]


def imports_of(module_file: str):
    tree = ast.parse((PROJECT_ROOT / "examora" / module_file).read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.append(("." * node.level) + (node.module or ""))
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


class PreExamModuleTests(LoggingTestBase):
    """Module A on its own: only the shared runner and a (fake) model worker."""

    def make(self):
        self.worker = FakeWorker()
        self.runner = VerificationRunner(S, self.log, self.worker, True, random.Random(1))
        self.passed, self.blocked = [], []
        self.module = PreExamVerification(S, self.log, self.runner,
                                          on_passed=self.passed.append,
                                          on_blocked=lambda: self.blocked.append(True))
        self.module.begin(self.now)

    def frame(self, analysis=GOOD, yaw=None):
        self.now += 0.1
        analysis = make_analysis(yaw=yaw) if yaw is not None else analysis
        self.runner.poll(self.now)
        if self.passed:
            return                       # access granted: the exam stage takes over
        if self.runner.run is not None:
            self.runner.advance(self.now, analysis)
        else:
            self.module.update(self.now, analysis)

    def head_turn(self):
        turned = 0.3 if self.runner.challenge.direction == "LEFT" else -0.3
        for yaw in [0.0] * 3 + [turned] * 3 + [0.0] * 3:
            self.frame(yaw=yaw)

    def test_does_not_depend_on_the_proctoring_modules(self):
        self.assertFalse([m for m in imports_of("pre_exam_verification.py") if "proctoring" in m])

    def test_successful_verification_grants_exam_access(self):
        self.make()
        for _ in range(12):
            self.frame()
        self.worker.complete(liveness=LIVE)
        self.frame()
        self.head_turn()
        self.frame()
        self.worker.complete(liveness=LIVE)
        self.frame()
        self.worker.complete(identity=MATCH)
        self.frame()
        self.assertEqual(len(self.passed), 1, "access granted exactly once")
        self.assertEqual([j.kind for j in self.worker.submitted],
                         [LIVENESS_JOB, LIVENESS_JOB, IDENTITY_JOB])
        self.assertIn("EXAM_START_APPROVED", self.events())

    def test_failed_verification_prevents_exam_access(self):
        self.make()
        for _ in range(S.max_pre_exam_attempts):
            for _ in range(12):
                self.frame()
            self.worker.complete(liveness=SPOOF)
            self.frame()
            self.now += S.pre_exam_retry_cooldown
        self.assertEqual(self.passed, [])
        self.assertEqual(self.blocked, [True])
        self.assertEqual(self.events().count("EXAM_START_BLOCKED"), S.max_pre_exam_attempts)

    def test_failed_verification_never_starts_the_proctoring_stage(self):
        worker = FakeWorker()
        session = ExamSession(S, self.logger, worker, landmarks_available=True,
                              rng=random.Random(1))
        for _ in range(S.max_pre_exam_attempts):
            for _ in range(12):
                self.now += 0.1
                session.update(self.now, GOOD)
            worker.complete(liveness=SPOOF)
            self.now += 0.1
            session.update(self.now, GOOD)                   # attempt rejected
            self.now += S.pre_exam_retry_cooldown
        self.assertIs(session.phase, Phase.BLOCKED)
        self.assertIsNone(session.schedule, "no periodic validation without exam access")
        self.assertNotIn("MONITORING_STARTED", self.events())


class PeriodicModuleTests(LoggingTestBase):
    """Module B on its own, started directly (no pre-exam stage)."""

    def test_one_random_check_per_interval_without_the_pre_exam_module(self):
        self.assertFalse([m for m in imports_of("proctoring/periodic_validation.py")
                          if "pre_exam" in m])
        worker = FakeWorker()
        runner = VerificationRunner(S, self.log, worker, True, random.Random(4))
        module = PeriodicValidation(S, self.log, runner, random.Random(4))
        module.start(self.now)
        for k in range(3):
            slot = module.schedule.slot
            while self.now + 1 < slot.scheduled_at:
                self.now += 1
                module.update(self.now, GOOD)
            self.assertEqual(len(worker.submitted), 2 * k, "nothing before the random moment")
            self.now += 1
            module.update(self.now, GOOD)                       # the check starts
            worker.complete(liveness=LIVE)
            runner.poll(self.now)
            runner.advance(self.now, GOOD)
            worker.complete(identity=MATCH)
            runner.poll(self.now)
            self.assertEqual(slot.status.value, "PASSED")
            self.assertTrue(slot.start <= slot.scheduled_at < slot.end)
        self.assertEqual(module.schedule.slot.index, 3)


class MultipleFaceModuleTests(LoggingTestBase):
    """Module C on its own, with the existing 3-second rule."""

    def test_existing_grace_period_is_unchanged(self):
        self.assertEqual(S.multiple_face_grace_seconds, 3.0)
        module = MultipleFaceMonitor(S, self.log)
        module.start()
        for _ in range(29):                                    # 2.9 s: no incident yet
            self.now += 0.1
            module.update(self.now, 2)
        self.assertNotIn("MULTIPLE_FACES", self.events())
        for _ in range(3):
            self.now += 0.1
            module.update(self.now, 3)
        self.assertEqual(self.events().count("MULTIPLE_FACES"), 1)
        for _ in range(20):
            self.now += 0.1
            module.update(self.now, 1)
        rows = read_events(self.log_path)
        self.assertIn("max faces seen: 3", rows[-1]["details"])


class TerminationRuleTests(LoggingTestBase):
    """The 10-second multiple-face rule, on a fake clock."""

    def faces(self, module, count, seconds):
        for _ in range(int(round(seconds * 10))):
            self.now += 0.1
            module.update(self.now, count)

    def test_terminates_at_ten_continuous_seconds_once(self):
        self.assertEqual(S.multiple_face_terminate_seconds, 10.0)
        module = MultipleFaceMonitor(S, self.log)
        module.start()
        self.faces(module, 2, 9.9)
        self.assertEqual(module.termination_reason, "")
        self.assertNotIn("EXAM_TERMINATED", self.events())
        self.faces(module, 2, 0.2)
        self.assertIn("10 continuous seconds", module.termination_reason)
        self.faces(module, 2, 5)
        self.assertEqual(self.events().count("EXAM_TERMINATED"), 1)
        self.assertLess(self.events().index("MULTIPLE_FACES"), self.events().index("EXAM_TERMINATED"))

    def test_detector_flicker_does_not_reset_but_a_real_break_does(self):
        module = MultipleFaceMonitor(S, self.log)
        module.start()
        self.faces(module, 2, 6)
        self.faces(module, 1, 0.3)          # flicker < clear_tolerance (0.7 s)
        self.faces(module, 2, 4)
        self.assertTrue(module.termination_reason, "6 + 4 s with a flicker = continuous")
        module = MultipleFaceMonitor(S, self.log)
        module.start()
        self.faces(module, 2, 6)
        self.faces(module, 1, 2)            # the second person really left
        self.faces(module, 2, 6)
        self.assertEqual(module.termination_reason, "")

    def test_session_stage_ends_in_terminated(self):
        session = ExamSession(S, self.logger, FakeWorker(), True, rng=random.Random(1),
                              stage="proctoring")
        two = make_analysis(faces=2)
        for _ in range(120):
            self.now += 0.1
            session.update(self.now, two)
        self.assertIs(session.phase, Phase.TERMINATED)


class StageTests(LoggingTestBase):
    def test_pre_exam_stage_stops_at_verified(self):
        worker = FakeWorker()
        session = ExamSession(S, self.logger, worker, True, rng=random.Random(1),
                              stage="pre_exam", stop_event=threading.Event())
        self.assertIsNone(session.proctoring.phone, "no phone module in Program 1")
        self.assertIsNone(session.proctoring.gaze, "no eye tracking in Program 1")

        def tick(analysis=GOOD):
            self.now += 0.1
            session.update(self.now, analysis)

        for _ in range(12):
            tick()
        worker.complete(liveness=LIVE)
        tick()
        turned = 0.3 if session.challenge.direction == "LEFT" else -0.3
        for yaw in [0.0] * 3 + [turned] * 3 + [0.0] * 3:
            tick(make_analysis(yaw=yaw))
        tick()
        worker.complete(liveness=LIVE)
        tick()
        worker.complete(identity=MATCH)
        tick()
        self.assertIs(session.phase, Phase.VERIFIED)
        for _ in range(50):
            tick(make_analysis(faces=2))
        self.assertIsNone(session.schedule)
        self.assertNotIn("MONITORING_STARTED", self.events())
        self.assertNotIn("MULTIPLE_FACES", self.events())

    def test_proctoring_stage_starts_monitoring_without_pre_exam(self):
        worker = FakeWorker()
        session = ExamSession(S, self.logger, worker, True, rng=random.Random(1),
                              stage="proctoring")
        self.now += 0.1
        session.update(self.now, GOOD)
        self.assertIs(session.phase, Phase.MONITORING)
        self.assertIsNotNone(session.schedule)
        self.assertNotIn("VERIFICATION_STARTED", self.events())


class _Model:
    MODEL_DESCRIPTION = "fake"

    def __init__(self, fail=False):
        self.available, self.state, self.error = False, "NOT_LOADED", ""
        self.fail = fail
        self.calls = 0
        self.closed = False

    def load(self):
        self.available, self.state = True, "READY"
        return True

    def analyse(self, image, timestamp):
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated model crash")
        return "ok"

    def close(self):
        self.closed = True


class ControllerTests(LoggingTestBase):
    def test_session_creates_phone_and_gaze_modules_sharing_one_frame_slot(self):
        stop = threading.Event()
        with mock.patch("examora.proctoring.phone_detection.PhoneDetector", lambda s: _Model()), \
                mock.patch("examora.proctoring.eye_tracking.GazeEstimator", lambda s: _Model()):
            session = ExamSession(S, self.logger, FakeWorker(), True, stop_event=stop)
        proctoring = session.proctoring
        self.assertIsInstance(proctoring.phone, PhoneMonitor)
        self.assertIsInstance(proctoring.gaze, GazeMonitor)
        self.assertIs(proctoring.phone.thread.frames, proctoring.frames)
        self.assertIs(proctoring.gaze.thread.frames, proctoring.frames)

    def test_disabled_modules_are_not_created(self):
        settings = S.with_overrides(phone_detection_enabled=False, gaze_tracking_enabled=False)
        session = ExamSession(settings, self.logger, FakeWorker(), True,
                              stop_event=threading.Event())
        self.assertIsNone(session.proctoring.phone)
        self.assertIsNone(session.proctoring.gaze)

    def test_one_module_crashing_does_not_stop_the_other_and_stop_releases_models(self):
        """Real threads: the phone model raises on every frame, eye tracking keeps working."""
        frames, stop = LatestFrame(), threading.Event()
        broken, healthy = _Model(fail=True), _Model()
        phone = PhoneMonitor(S, self.log, frames, stop, broken)
        gaze = GazeMonitor(S, self.log, frames, stop, healthy)
        controller = ProctoringController(S, self.log, None, random.Random(1),
                                          phone=phone, gaze=gaze, frames=frames)
        threads = controller.threads
        with mock.patch("traceback.print_exc"):               # keep the test output clean
            controller.start_threads()
            for t in threads:
                t.loaded.wait(2)
            for t in threads:
                t.active.set()
            frames.wanted = True
            image = np.zeros((48, 64, 3), np.uint8)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and (healthy.calls < 5 or broken.calls < 5):
                frames.put(image, time.monotonic())
                time.sleep(0.02)
            self.assertGreaterEqual(broken.calls, 5)
            self.assertGreaterEqual(healthy.calls, 5, "healthy module kept analysing")
            self.assertTrue(all(t.is_alive() for t in threads), "the crash did not kill a thread")
            self.assertGreater(len(threads[1].drain()), 0)
            stop.set()
            controller.stop(timeout=2)
        self.assertFalse(any(t.is_alive() for t in threads), "threads stopped")
        self.assertTrue(broken.closed and healthy.closed, "models released")
        self.assertFalse(frames.wanted)


class SharedCameraTests(TempDirMixin, unittest.TestCase):
    """The real entry point opens exactly one camera, shares its frames and releases it."""

    def test_single_webcam_opened_shared_and_released(self):
        import examora.app as app
        from tests.test_app_entry import FakeCamera, FakeGui, FakeWorker as AppWorker, make_detector

        counts = {"created": 0, "opened": 0, "released": 0, "reads": 0}

        class CountingCamera(FakeCamera):
            def __init__(self, settings):
                super().__init__(settings)
                counts["created"] += 1

            def open(self):
                counts["opened"] += 1
                return True

            def read(self):
                counts["reads"] += 1
                return super().read()

            def release(self):
                counts["released"] += 1

        distributed = []
        real_distribute = app.ExamSession.update

        def spy_update(session, now, analysis, frame=None):
            distributed.append(frame is not None)
            return real_distribute(session, now, analysis, frame)

        log = self.tmp / "events.csv"
        settings = S.with_overrides(challenge_directions=("LEFT",), initial_stable_seconds=0.2,
                                    phone_detection_enabled=False, gaze_tracking_enabled=False)
        with mock.patch.object(app, "DEFAULT_SETTINGS", settings), \
                mock.patch.object(app, "Camera", CountingCamera), \
                mock.patch.object(app, "FaceDetector", make_detector(True)), \
                mock.patch.object(app, "VerificationWorker", AppWorker), \
                mock.patch.object(app.ExamSession, "update", spy_update), \
                mock.patch.object(app, "cv2", FakeGui(log, time_limit=15)):
            code = app.main(["--log-file", str(log)])
        events = [r["event_type"] for r in read_events(log)]
        self.assertEqual(code, 0)
        self.assertEqual((counts["created"], counts["opened"], counts["released"]), (1, 1, 1))
        self.assertTrue(distributed and all(distributed), "every frame handed to the modules")
        self.assertEqual(events[0], "SESSION_STARTED")
        self.assertIn("EXAM_START_APPROVED", events)
        self.assertEqual(events[-1], "SESSION_ENDED")


if __name__ == "__main__":
    unittest.main()
