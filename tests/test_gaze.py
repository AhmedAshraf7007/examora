"""Eye tracking: landmark features, direction classification and duration logic."""

import unittest

import numpy as np

from tests.helpers import PROJECT_ROOT  # noqa: F401  (adds the project to sys.path)

from examora.config import DEFAULT_SETTINGS
from examora.gaze import (AWAY, CENTER, CLOSED, DOWN, LEFT, NO_FACE, RIGHT, UP, GazeBaseline,
                          GazeCalibrator, GazeFeatures, GazeTracker, classify_gaze,
                          features_from_landmarks)

S = DEFAULT_SETTINGS
BASE = GazeBaseline(head_yaw=0.0, iris_h=0.0, head_pitch=0.6, eye_v=0.0)


def face_points(nose_dx=0.0, iris_dx=0.0, nose_y=136.0):
    """478 Face Mesh points: eyes 60 px apart (corners 30 px wide), nose, mouth, irises."""
    p = np.zeros((478, 2))
    p[33], p[133] = (85, 100), (115, 100)          # image-left eye
    p[362], p[263] = (145, 100), (175, 100)        # image-right eye
    p[468] = (100 + iris_dx, 100)
    p[473] = (160 + iris_dx, 100)
    p[1] = (130 + nose_dx, nose_y)
    p[13], p[14] = (130, 158), (130, 162)
    return p


def features(**kw) -> GazeFeatures:
    return GazeFeatures(True, **kw)


class FeatureTests(unittest.TestCase):
    def test_frontal_face_is_centred(self):
        f = features_from_landmarks(face_points(), {})
        self.assertAlmostEqual(f.head_yaw, 0.0)
        self.assertAlmostEqual(f.iris_h, 0.0)
        self.assertAlmostEqual(f.head_pitch, 0.6)

    def test_signs_match_the_challenge_convention(self):
        # nose towards image-right = head turned to the student's LEFT = positive yaw
        self.assertAlmostEqual(features_from_landmarks(face_points(nose_dx=12), {}).head_yaw, 0.2)
        # irises towards image-right = eyes turned to the student's LEFT = positive
        self.assertAlmostEqual(features_from_landmarks(face_points(iris_dx=6), {}).iris_h, 0.2)
        mirrored = features_from_landmarks(face_points(nose_dx=12, iris_dx=6), {}, yaw_sign=-1.0)
        self.assertLess(mirrored.head_yaw, 0)
        self.assertLess(mirrored.iris_h, 0)

    def test_blendshapes_are_averaged_over_both_eyes(self):
        shapes = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.7, "eyeLookDownLeft": 0.6,
                  "eyeLookDownRight": 0.4, "eyeLookUpLeft": 0.1, "eyeLookUpRight": 0.1}
        f = features_from_landmarks(face_points(), shapes)
        self.assertAlmostEqual(f.blink, 0.8)
        self.assertAlmostEqual(f.eye_v, 0.4)

    def test_too_few_points_gives_none(self):
        self.assertIsNone(features_from_landmarks(np.zeros((468, 2)), {}))


class ClassifyTests(unittest.TestCase):
    def check(self, expected, **kw):
        values = dict(head_yaw=0.0, iris_h=0.0, head_pitch=0.6, eye_v=0.0)
        values.update(kw)
        self.assertEqual(classify_gaze(features(**values), BASE, S), expected, kw)

    def test_directions(self):
        self.check(CENTER)
        self.check(CENTER, head_yaw=0.15, iris_h=0.03)        # small natural movement
        self.check(LEFT, iris_h=0.13)                          # eyes only
        self.check(RIGHT, head_yaw=-0.32)                      # head only
        self.check(DOWN, head_pitch=0.78)
        self.check(DOWN, eye_v=0.4)
        self.check(UP, eye_v=-0.4)
        self.check(AWAY, head_yaw=0.6)

    def test_head_turn_compensated_by_eyes_is_still_on_screen(self):
        self.check(CENTER, head_yaw=0.30, iris_h=-0.11)

    def test_blink_and_missing_face_are_neutral_states(self):
        self.check(CLOSED, blink=0.8)
        self.assertEqual(classify_gaze(GazeFeatures(False), BASE, S), NO_FACE)

    def test_baseline_shifts_the_centre(self):
        side_camera = GazeBaseline(head_yaw=0.25, iris_h=0.0, head_pitch=0.6, eye_v=0.0)
        self.assertEqual(classify_gaze(features(head_yaw=0.25, head_pitch=0.6), side_camera, S),
                         CENTER)


class CalibratorTests(unittest.TestCase):
    def test_median_of_open_eyed_frontal_samples(self):
        calibrator = GazeCalibrator(S)
        baseline, t = None, 0.0
        for i in range(60):
            t += 0.066
            f = features(head_yaw=0.05, iris_h=0.01, head_pitch=0.7, eye_v=-0.4)
            if i % 10 == 0:
                f = features(head_yaw=0.05, blink=0.9)          # blink: ignored
            if i % 10 == 5:
                f = features(head_yaw=0.8)                      # turned away: ignored
            baseline = baseline or calibrator.add(t, f)
        self.assertIsNotNone(baseline)
        self.assertAlmostEqual(baseline.head_pitch, 0.7)
        self.assertAlmostEqual(baseline.eye_v, -0.4)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = GazeTracker(S)     # side 4 s, down 6 s, away 3 s, tolerance 0.8 s
        self.now = 50.0

    def feed(self, direction, seconds, step=0.066):
        events = []
        end = self.now + seconds
        while self.now < end - 1e-9:
            self.now += step
            event = self.tracker.update(self.now, direction)
            if event:
                events.append(event)
        return events

    def test_brief_look_away_is_not_an_incident(self):
        self.feed(CENTER, 1)
        self.assertEqual(self.feed(LEFT, 3.0) + self.feed(CENTER, 2), [])

    def test_prolonged_side_look_opens_once_and_closes_with_duration(self):
        self.assertEqual(self.feed(LEFT, 4.2), ["opened"])
        self.assertEqual(self.tracker.direction, LEFT)
        self.assertEqual(self.feed(LEFT, 5), [], "one episode = one incident")
        self.assertEqual(self.feed(CENTER, 1.0), ["closed"])
        self.assertAlmostEqual(self.tracker.last_duration, 9.2, delta=0.15)
        self.assertEqual(self.tracker.last_direction, LEFT)

    def test_blinks_do_not_reset_or_count(self):
        events = []
        for _ in range(5):
            events += self.feed(RIGHT, 0.7) + self.feed(CLOSED, 0.2)
        self.assertEqual(events, ["opened"])
        self.assertEqual(self.tracker.direction, RIGHT)

    def test_quick_glances_back_do_not_reset_the_timer(self):
        events = []
        for _ in range(4):
            events += self.feed(DOWN, 1.5) + self.feed(CENTER, 0.4)
        self.assertEqual(events, ["opened"])

    def test_normal_reading_with_blinks_never_warns(self):
        events = []
        for _ in range(30):
            events += self.feed(CENTER, 2.5) + self.feed(CLOSED, 0.2) + self.feed(LEFT, 1.0)
        self.assertEqual(events, [])

    def test_eyes_closed_longer_than_a_blink_counts_as_down(self):
        self.assertEqual(self.feed(CLOSED, 7.5), ["opened"])
        self.assertEqual(self.tracker.direction, DOWN)

    def test_away_has_its_own_shorter_limit(self):
        self.assertEqual(self.feed(AWAY, 3.1), ["opened"])

    def test_up_is_not_flagged_by_default(self):
        self.assertEqual(self.feed(UP, 20), [])


if __name__ == "__main__":
    unittest.main()
