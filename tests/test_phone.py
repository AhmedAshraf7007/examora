"""Phone detection: YOLO output decoding (fake ONNX session) and confirmation logic."""

import unittest

import numpy as np

from tests.helpers import PROJECT_ROOT  # noqa: F401  (adds the project to sys.path)

from examora.config import DEFAULT_SETTINGS
from examora.phone import PhoneDetection, PhoneDetector, PhoneTracker

PHONE = [PhoneDetection((300, 200, 60, 110), 0.8)]


class FakeSession:
    """Returns a YOLO-style (1, 84, N) output with the given candidate boxes."""

    def __init__(self, candidates):
        self.candidates = candidates   # (cx, cy, w, h, class_id, score) in 640x640 input space

    def run(self, outputs, feeds):
        out = np.zeros((1, 84, max(1, len(self.candidates))), np.float32)
        for i, (cx, cy, w, h, cls, score) in enumerate(self.candidates):
            out[0, :4, i] = (cx, cy, w, h)
            out[0, 4 + cls, i] = score
        return [out]


def detector_with(candidates, **overrides):
    detector = PhoneDetector(DEFAULT_SETTINGS.with_overrides(**overrides))
    detector._session, detector._input_name, detector.available = FakeSession(candidates), "x", True
    return detector


class PhoneDetectorTests(unittest.TestCase):
    frame = np.zeros((480, 640, 3), np.uint8)     # letterboxed with 80 px padding top/bottom

    def test_box_is_mapped_back_to_the_frame(self):
        detections = detector_with([(330, 335, 60, 110, 67, 0.9)]).detect(self.frame)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].box, (300, 200, 60, 110))
        self.assertAlmostEqual(detections[0].confidence, 0.9, places=5)

    def test_other_classes_and_low_scores_are_ignored(self):
        detector = detector_with([(330, 335, 60, 110, 0, 0.99),      # a person
                                  (100, 300, 60, 110, 67, 0.30)])    # weak phone
        self.assertEqual(detector.detect(self.frame), [])

    def test_tiny_boxes_and_duplicates_are_removed(self):
        detector = detector_with([(330, 335, 60, 110, 67, 0.9),
                                  (332, 336, 58, 108, 67, 0.7),      # same phone (NMS)
                                  (500, 300, 6, 6, 67, 0.9)])        # 36 px^2 speck
        detections = detector.detect(self.frame)
        self.assertEqual([d.confidence for d in detections], [detections[0].confidence])
        self.assertGreater(detections[0].confidence, 0.85)

    def test_missing_model_is_reported_not_raised(self):
        detector = PhoneDetector(DEFAULT_SETTINGS.with_overrides(
            phone_model=PROJECT_ROOT / "models" / "does-not-exist.onnx"))
        self.assertFalse(detector.load())
        self.assertIn("fetch_models", detector.error)
        self.assertEqual(detector.detect(self.frame), [])


    def test_lookalike_class_scoring_higher_rejects_the_box(self):
        detector = detector_with([(330, 335, 60, 110, 67, 0.6)])
        out = detector._session.run(None, None)[0]
        self.assertEqual(len(detector.detect(self.frame)), 1)
        out[0, 4 + 65, 0] = 0.7                             # same box: "remote" scores higher
        detector._session = type("Fixed", (), {"run": lambda self, o, f: [out]})()
        self.assertEqual(detector.detect(self.frame), [])

    def test_rectangular_model_input_needs_no_padding(self):
        detector = detector_with([(330, 255, 60, 110, 67, 0.9)])
        detector._input_hw = (480, 640)
        self.assertEqual(detector.detect(self.frame)[0].box, (300, 200, 60, 110))


WEAK = [PhoneDetection((300, 200, 60, 110), 0.35)]      # above track, below start threshold
ELSEWHERE = [PhoneDetection((20, 20, 60, 110), 0.8)]


class PhoneTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PhoneTracker(DEFAULT_SETTINGS)    # 3 of 5, banner off 3 s, cooldown 15 s
        self.now = 100.0

    def feed(self, pattern):
        """1 = strong phone, w = weak phone, e = strong box elsewhere, 0 = none; every 0.25 s."""
        events = []
        for c in pattern:
            self.now += 0.25
            dets = {"1": PHONE, "w": WEAK, "e": ELSEWHERE}.get(c, [])
            event = self.tracker.update(self.now, dets)
            if event:
                events.append(event)
        return events

    def test_single_frame_false_positive_never_warns(self):
        self.assertEqual(self.feed("1000010000100001"), [])

    def test_confirmed_after_k_of_n_frames_and_only_once(self):
        self.assertEqual(self.feed("10"), [])
        self.assertEqual(self.feed("11"), ["opened"])          # 3 hits in the last 4
        self.assertEqual(self.feed("1" * 40), [], "continuous phone = one incident")
        self.assertAlmostEqual(self.tracker.peak_confidence, 0.8)
        self.assertTrue(self.tracker.warning_active)

    def test_hits_at_different_places_do_not_confirm(self):
        self.assertEqual(self.feed("1e1e1e1e"), [])

    def test_weak_detections_cannot_start_but_keep_an_event_alive(self):
        self.assertEqual(self.feed("w" * 20), [])
        self.feed("111")
        self.assertEqual(self.feed("w" * 40), [], "hysteresis: still the same event")
        self.assertTrue(self.tracker.warning_active)

    def test_brief_occlusion_does_not_create_a_second_incident(self):
        self.feed("111")
        self.assertEqual(self.feed("0000" + "111" + "00000" + "11"), [])   # gaps < 3 s

    def test_reappearance_within_cooldown_is_merged_into_the_same_event(self):
        self.feed("111" + "1" * 8)
        self.assertEqual(self.feed("0" * 12), ["hidden"])                   # banner off
        self.assertFalse(self.tracker.warning_active)
        self.assertTrue(self.tracker.event_open)
        self.assertEqual(self.feed("0" * 8 + "111"), ["resumed"])          # within 15 s
        self.assertEqual(self.tracker.reappearances, 1)

    def test_closed_after_cooldown_with_total_duration_then_new_event(self):
        self.feed("111" + "1" * 8)
        events = self.feed("0" * 60)                                         # 15 s without
        self.assertEqual(events, ["hidden", "closed"])
        self.assertAlmostEqual(self.tracker.duration, 2.5, places=2)
        self.assertEqual(self.feed("111"), ["opened"])
        self.assertEqual(self.tracker.reappearances, 0)


if __name__ == "__main__":
    unittest.main()
