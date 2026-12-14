"""
Evidence recorder (Program 2): screenshots, 5 s + 7 s video clips, violations.json.
Frames are synthetic: their brightness encodes the time (10 grey levels per second),
so the saved video shows exactly which seconds it covers.
"""

import json
import time
import unittest

import cv2
import numpy as np

from tests.helpers import TempDirMixin, make_analysis

from examora.config import DEFAULT_SETTINGS
from examora.events import EVENT_CATEGORIES, EventType
from examora.evidence import EvidenceRecorder, violation_type


def row(event: EventType, details="", score="", phase="MONITORING", stamp="2026-12-12T14:30:00"):
    return {"timestamp": stamp, "session_id": "T", "event_type": event.value,
            "category": EVENT_CATEGORIES[event], "phase": phase, "result": "",
            "score": score, "details": details}


def frame_at(t: float):
    return np.full((480, 640, 3), int(t * 10) % 256, np.uint8)


class EvidenceTestBase(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.t = 0.0
        self.settings = DEFAULT_SETTINGS.with_overrides(evidence_dir=self.tmp / "image")

    def make(self, **ids):
        self.recorder = EvidenceRecorder(self.settings, "proctor-T", clock=lambda: self.t, **ids)
        return self.recorder

    def run_until(self, end, fps=30.0, analysis=None):
        while self.t < end - 1e-9:
            self.t = round(self.t + 1.0 / fps, 6)
            self.recorder.add_frame(frame_at(self.t), analysis or make_analysis())

    def records(self):
        return json.loads(self.recorder.json_path.read_text(encoding="utf-8"))["violations"]

    def video(self, record):
        cap = cv2.VideoCapture(str(self.recorder.directory / record["video"]))
        frames = []
        ok, image = cap.read()
        while ok:
            frames.append(float(image.mean()))
            ok, image = cap.read()
        cap.release()
        return frames


class FolderAndMetadataTests(EvidenceTestBase):
    def test_folders_under_image_with_given_ids(self):
        recorder = self.make(exam_id="123", student_id="456")
        base = self.tmp / "image" / "exam_123" / "student_456"
        self.assertEqual(recorder.directory, base)
        self.assertTrue((base / "screenshots").is_dir() and (base / "videos").is_dir())
        recorder.close()

    def test_temporary_ids_when_not_available(self):
        recorder = self.make()
        self.assertEqual(recorder.directory.parent.name, "exam_local-proctor-T")
        self.assertEqual(recorder.directory.name, "student_local-proctor-T")
        self.run_until(1)
        recorder.on_event(row(EventType.FACE_MISSING, "no face for 5s"))
        recorder.close()
        self.assertTrue(self.records()[0]["ids_temporary"])

    def test_record_fields(self):
        self.make(exam_id="123", student_id="456")
        self.run_until(10)
        self.recorder.on_event(row(EventType.PHONE_DETECTED, "Mobile Phone Detected", "0.8200"))
        self.run_until(18)
        self.recorder.close()
        record = self.records()[0]
        self.assertEqual(record["violation_id"], "V001")
        self.assertEqual(record["violation_type"], "phone_detection")
        self.assertEqual((record["student_id"], record["exam_id"]), ("456", "123"))
        self.assertEqual(record["timestamp"], "2026-12-12T14:30:00")
        self.assertRegex(record["screenshot"], r"^screenshots/phone_detection_001_\d{8}-\d{6}\.jpg$")
        self.assertRegex(record["video"], r"^videos/phone_detection_001_\d{8}-\d{6}\.mp4$")
        self.assertEqual(record["confidence"], 0.82)
        self.assertEqual(record["review_status"], "PENDING")
        self.assertEqual(record["video_status"], "saved")

    def test_numbering_continues_in_a_later_run(self):
        self.make(exam_id="123", student_id="456")
        self.run_until(1)
        self.recorder.on_event(row(EventType.FACE_MISSING))
        self.recorder.close()
        self.make(exam_id="123", student_id="456")
        self.run_until(2)
        self.recorder.on_event(row(EventType.GAZE_AWAY, score="4.1"))
        self.recorder.close()
        self.assertEqual([r["violation_id"] for r in self.records()], ["V001", "V002"])


class ViolationTypeTests(unittest.TestCase):
    def test_every_existing_violation_is_mapped(self):
        cases = {
            row(EventType.PHONE_DETECTED)["event_type"]: "phone_detection",
            row(EventType.MULTIPLE_FACES)["event_type"]: "multiple_faces",
            row(EventType.EXAM_TERMINATED)["event_type"]: "exam_terminated",
            row(EventType.GAZE_AWAY)["event_type"]: "eye_tracking",
            row(EventType.FACE_MISSING)["event_type"]: "face_missing",
            row(EventType.VERIFICATION_MISSED)["event_type"]: "face_validation_failed",
        }
        for event, kind in cases.items():
            self.assertEqual(violation_type(row(EventType(event))), kind, event)
        mismatch = row(EventType.REVIEW_REQUIRED, "interval 2: PERIODIC FAILED: identity=MISMATCH")
        spoof = row(EventType.REVIEW_REQUIRED, "interval 2: PERIODIC FAILED: liveness=SPOOF")
        self.assertEqual(violation_type(mismatch), "face_mismatch")
        self.assertEqual(violation_type(spoof), "face_validation_failed")

    def test_non_violations_are_ignored(self):
        for event in (EventType.PHONE_CLEARED, EventType.GAZE_RETURNED, EventType.FACE_DETECTED,
                      EventType.MULTIPLE_FACES_CLEARED, EventType.IDENTITY_MISMATCH,
                      EventType.VERIFICATION_COMPLETED, EventType.GAZE_CALIBRATED):
            self.assertIsNone(violation_type(row(event)), event)
        self.assertIsNone(violation_type(row(EventType.REVIEW_REQUIRED, phase="PRE_EXAM")))


class VideoTests(EvidenceTestBase):
    def test_clip_has_5_seconds_before_and_7_after(self):
        self.make()
        self.run_until(10)
        self.recorder.on_event(row(EventType.PHONE_DETECTED, score="0.8"))
        self.run_until(20)
        self.recorder.close()
        record = self.records()[0]
        self.assertAlmostEqual(record["seconds_before"], 5.0, delta=0.1)
        self.assertAlmostEqual(record["seconds_after"], 7.0, delta=0.1)
        self.assertAlmostEqual(record["video_fps"], 15.0, delta=0.5)
        frames = self.video(record)
        self.assertAlmostEqual(len(frames), 12 * 15, delta=3)
        self.assertAlmostEqual(frames[0], 50, delta=3, msg="first frame ~ t=5 s")
        self.assertAlmostEqual(frames[-1], 170, delta=3, msg="last frame ~ t=17 s")
        self.assertEqual(record["video_codec"], "h264")

    def test_screenshot_full_quality_boxes_on_a_copy(self):
        self.make()
        self.run_until(5)
        frame = frame_at(5.0)
        analysis = make_analysis()                       # face box (50, 50, 150, 150)
        self.recorder.add_frame(frame, analysis)
        before = frame.copy()
        self.recorder.extra_boxes = lambda: [((300, 200, 60, 110), "phone 0.82")]
        self.recorder.on_event(row(EventType.PHONE_DETECTED, score="0.82"))
        self.recorder.close()
        self.assertTrue(np.array_equal(frame, before), "the AI's frame is never modified")
        image = cv2.imread(str(self.recorder.directory / self.records()[0]["screenshot"]))
        self.assertEqual(image.shape, (480, 640, 3), "full resolution")
        self.assertGreater(image[50, 100, 1], 150, "green face box drawn")
        self.assertGreater(image[200, 330, 2], 200, "orange phone box drawn")

    def test_continuous_violation_gives_one_set_of_files(self):
        self.make()
        self.run_until(10)
        for _ in range(100):                             # the same violation again and again
            self.recorder.on_event(row(EventType.PHONE_DETECTED, score="0.8"))
            self.run_until(self.t + 0.1)
        self.run_until(40)
        self.recorder.close()
        records = self.records()
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]["merged_events"]), 99)
        self.assertEqual(len(list((self.recorder.directory / "screenshots").iterdir())), 1)
        self.assertEqual(len(list((self.recorder.directory / "videos").iterdir())), 1)
        self.assertLessEqual(records[0]["seconds_before"] + records[0]["seconds_after"],
                             self.settings.evidence_max_clip_seconds + 0.2, "clip length capped")

    def test_overlapping_different_violations_keep_full_evidence(self):
        self.make()
        self.run_until(10)
        self.recorder.on_event(row(EventType.PHONE_DETECTED, score="0.8"))
        self.run_until(12)
        self.recorder.on_event(row(EventType.GAZE_AWAY, score="4.0"))
        self.run_until(25)
        self.recorder.close()
        phone, gaze = self.records()
        self.assertEqual((phone["violation_type"], gaze["violation_type"]),
                         ("phone_detection", "eye_tracking"))
        self.assertNotEqual(phone["video"], gaze["video"])
        for record in (phone, gaze):
            self.assertAlmostEqual(record["seconds_before"], 5.0, delta=0.1)
            self.assertAlmostEqual(record["seconds_after"], 7.0, delta=0.1)
        self.assertAlmostEqual(self.video(gaze)[0], 70, delta=3, msg="gaze clip starts at t=7 s")

    def test_exam_ending_early_finishes_the_clip_and_says_so(self):
        self.make()
        self.run_until(10)
        self.recorder.on_event(row(EventType.EXAM_TERMINATED, "more than one face for 10 s"))
        self.run_until(12)
        self.recorder.close()
        record = self.records()[0]
        self.assertEqual(record["video_status"], "saved")
        self.assertAlmostEqual(record["seconds_after"], 2.0, delta=0.1)
        self.assertIn("truncated", record["video_note"])
        self.assertFalse(self.recorder.writer_alive, "writer thread stopped")

    def test_camera_loop_is_not_blocked_while_videos_are_written(self):
        self.make()
        self.run_until(10)
        self.recorder.on_event(row(EventType.PHONE_DETECTED, score="0.8"))
        self.run_until(17.5)                               # the phone clip goes to the writer
        self.recorder.on_event(row(EventType.GAZE_AWAY, score="4.0"))
        slowest = 0.0
        for _ in range(60):
            started = time.perf_counter()
            self.t = round(self.t + 1 / 30, 6)
            self.recorder.add_frame(frame_at(self.t), make_analysis())
            slowest = max(slowest, time.perf_counter() - started)
        self.recorder.close()
        self.assertLess(slowest, 0.02, "add_frame never waits for encoding / disk")


if __name__ == "__main__":
    unittest.main()
