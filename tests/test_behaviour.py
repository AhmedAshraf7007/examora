"""
Phone detection (Module D) and eye tracking (Module E) driven by the proctoring
controller, with the event log (fake models, no threads started). Same scenarios
and assertions as before the modules were separated; only the construction changed.
"""

import random
import threading
import unittest

import numpy as np

from tests.helpers import TempDirMixin

from examora.config import DEFAULT_SETTINGS
from examora.events import EventLogger, read_events
from examora.gaze import GazeFeatures
from examora.phone import PhoneDetection
from examora.proctoring import GazeMonitor, LatestFrame, PhoneMonitor, ProctoringController

PHONE = [PhoneDetection((300, 200, 60, 110), 0.82)]
LOOKING = GazeFeatures(True, head_yaw=0.0, iris_h=0.0, head_pitch=0.6, eye_v=0.0)
LOOKING_LEFT = GazeFeatures(True, head_yaw=0.35, iris_h=0.05, head_pitch=0.6, eye_v=0.0)


class FakeModel:
    MODEL_DESCRIPTION = "fake"

    def __init__(self, available=True):
        self.available = available
        self.state = "READY" if available else "FAILED"
        self.error = "" if available else "weights missing"


class PhoneAndGazeModuleTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.log_path = self.tmp / "events.csv"
        self.logger = EventLogger(self.log_path, session_id="T", echo=False)
        self.frames = LatestFrame()
        self.make()
        self.now = 1000.0

    def log(self, event, details="", result="", score=None):
        self.logger.log(event, details, result, score, self.phase)   # as ExamSession._log

    def make(self, phone_ok=True, gaze_ok=True):
        self.phase = ""
        stop = threading.Event()
        phone = PhoneMonitor(DEFAULT_SETTINGS, self.log, self.frames, stop, FakeModel(phone_ok))
        gaze = GazeMonitor(DEFAULT_SETTINGS, self.log, self.frames, stop, FakeModel(gaze_ok))
        self.monitor = ProctoringController(DEFAULT_SETTINGS, self.log, None, random.Random(1),
                                            phone=phone, gaze=gaze, frames=self.frames)
        self.monitor.phone_thread, self.monitor.gaze_thread = phone.thread, gaze.thread
        for thread in self.monitor.threads:
            thread.loaded.set()

    def tick(self, phone=None, gaze=None, seconds=0.066, frames=1, monitoring=True,
             challenge=False):
        for _ in range(frames):
            self.now += seconds
            if phone is not None:
                self.monitor.phone_thread.results.put((self.now, phone))
            if gaze is not None:
                self.monitor.gaze_thread.results.put((self.now, gaze))
            self.phase = "MONITORING" if monitoring else ""
            self.monitor.update_models(self.now, monitoring, challenge, "identity OK")

    def rows(self, event_type=None):
        rows = read_events(self.log_path)
        return [r for r in rows if event_type is None or r["event_type"] == event_type]

    def calibrate(self):
        self.tick(gaze=LOOKING, frames=60)
        self.assertEqual(len(self.rows("GAZE_CALIBRATED")), 1)

    def test_nothing_is_analysed_before_the_exam_is_running(self):
        self.tick(phone=PHONE, gaze=LOOKING_LEFT, frames=100, monitoring=False)
        self.assertEqual(self.rows("PHONE_DETECTED") + self.rows("GAZE_CALIBRATED"), [])
        self.assertFalse(self.frames.wanted, "no frame copies outside monitoring")
        self.assertEqual(len(self.rows("BEHAVIOUR_MODELS_READY")), 1)

    def test_phone_incident_logged_once_with_details_and_cleared(self):
        self.tick(phone=PHONE, seconds=0.25, frames=30)
        detected = self.rows("PHONE_DETECTED")
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["category"], "INCIDENT")
        self.assertEqual(detected[0]["phase"], "MONITORING")
        self.assertEqual(detected[0]["score"], "0.8200")
        self.assertIn("incident #1", detected[0]["details"])
        self.assertIn("Mobile Phone Detected", detected[0]["details"])
        self.assertIn("verification status: identity OK", detected[0]["details"])
        self.assertTrue(self.monitor.alerts(self.now)[0].startswith("MOBILE PHONE DETECTED"))
        self.tick(phone=[], seconds=0.25, frames=14)              # 3.5 s: banner off
        self.assertEqual(self.monitor.alerts(self.now), [])
        self.assertEqual(self.rows("PHONE_CLEARED"), [], "event still open during cooldown")
        self.tick(phone=PHONE, seconds=0.25, frames=6)            # back: same event
        self.assertEqual(len(self.rows("PHONE_DETECTED")), 1, "no second warning")
        self.tick(phone=[], seconds=0.25, frames=64)              # 16 s without a phone
        cleared = self.rows("PHONE_CLEARED")
        self.assertEqual(len(cleared), 1)
        self.assertGreater(float(cleared[0]["score"]), 10.0)     # duration in seconds
        self.assertIn("1 re-appearance(s) merged", cleared[0]["details"])

    def test_gaze_incident_records_direction_and_duration(self):
        self.calibrate()
        self.tick(gaze=LOOKING_LEFT, frames=70)                   # ~4.6 s
        away = self.rows("GAZE_AWAY")
        self.assertEqual(len(away), 1)
        self.assertEqual(away[0]["category"], "INCIDENT")
        self.assertEqual(away[0]["result"], "LEFT")
        self.assertGreaterEqual(float(away[0]["score"]), 4.0)
        self.assertIn("LEFT", self.monitor.alerts(self.now)[0])
        self.tick(gaze=LOOKING, frames=20)
        returned = self.rows("GAZE_RETURNED")
        self.assertEqual(len(returned), 1)
        self.assertEqual(returned[0]["result"], "LEFT")

    def test_no_gaze_warning_before_the_time_limit(self):
        self.calibrate()
        self.tick(gaze=LOOKING_LEFT, frames=40)                   # ~2.6 s < 4 s
        self.assertEqual(self.monitor.alerts(self.now), [])
        self.tick(gaze=LOOKING, frames=20)
        self.assertEqual(self.rows("GAZE_AWAY"), [])

    def test_gaze_is_paused_during_the_head_turn_challenge(self):
        self.calibrate()
        self.tick(gaze=LOOKING_LEFT, frames=150, challenge=True)
        self.assertEqual(self.rows("GAZE_AWAY"), [])
        self.assertFalse(self.monitor.gaze_thread.active.is_set())
        self.assertTrue(self.monitor.phone_thread.active.is_set(), "phone detection keeps running")

    def test_unavailable_module_is_logged_and_the_other_still_works(self):
        self.make(phone_ok=False)
        self.tick(phone=PHONE, seconds=0.25, frames=20)
        failed = self.rows("MODEL_INIT_FAILED")
        self.assertEqual(len(failed), 1)
        self.assertIn("phone detection unavailable", failed[0]["details"])
        self.assertEqual(self.rows("PHONE_DETECTED"), [])
        self.tick(gaze=LOOKING, frames=60)
        self.assertEqual(len(self.rows("GAZE_CALIBRATED")), 1)

    def test_shutdown_closes_open_incidents(self):
        self.calibrate()
        self.tick(phone=PHONE, gaze=LOOKING_LEFT, frames=70)
        self.monitor.stop(timeout=0)
        self.assertIn("session ended", self.rows("PHONE_CLEARED")[0]["details"])
        self.assertIn("session ended", self.rows("GAZE_RETURNED")[0]["details"])


class LatestFrameTests(unittest.TestCase):
    def test_frames_are_copied_only_when_wanted(self):
        slot = LatestFrame()
        image = np.zeros((4, 4, 3), np.uint8)
        slot.put(image, 1.0)
        self.assertIsNone(slot.wait_newer(0, 0.01))
        slot.wanted = True
        slot.put(image, 2.0)
        image[:] = 255                                   # caller reuses its buffer
        frame = slot.wait_newer(0, 0.01)
        self.assertEqual(frame.timestamp, 2.0)
        self.assertEqual(int(frame.image.max()), 0)
        self.assertIsNone(slot.wait_newer(frame.seq, 0.01), "never hands out the same frame twice")


if __name__ == "__main__":
    unittest.main()
