import math
import random
import unittest
from collections import Counter

import numpy as np

from tests.helpers import landmarks_for_yaw

from examora.camera import CapturedFrame
from examora.config import DEFAULT_SETTINGS
from examora.detection import estimate_yaw_ratio
from examora.liveness import (ChallengeStatus, HeadTurnChallenge, LivenessStatus,
                              PassiveLivenessChecker, classify_live_probabilities,
                              select_challenge_direction)

S = DEFAULT_SETTINGS


class ClassificationTests(unittest.TestCase):
    def classify(self, probabilities):
        return classify_live_probabilities(probabilities, 0.8, 0.35).status

    def test_thresholds(self):
        self.assertIs(self.classify([0.95, 0.9, 0.92]), LivenessStatus.LIVE)
        self.assertIs(self.classify([0.1, 0.2, 0.05]), LivenessStatus.SPOOF)
        self.assertIs(self.classify([0.6, 0.7, 0.5]), LivenessStatus.UNCERTAIN)
        self.assertIs(self.classify([]), LivenessStatus.UNAVAILABLE)

    def test_one_spoof_looking_frame_prevents_live(self):
        self.assertIs(self.classify([0.99, 0.99, 0.99, 0.3]), LivenessStatus.UNCERTAIN)

    def test_live_requires_every_frame_above_threshold(self):
        # mean 0.86 would have passed the old mean-based rule
        self.assertIs(self.classify([0.95, 0.95, 0.79, 0.75]), LivenessStatus.UNCERTAIN)

    def test_default_thresholds_on_logged_sessions(self):
        """Scores recorded in logs/examora_events.csv on 2026-10-24."""
        s = S
        classify = lambda p: classify_live_probabilities(  # noqa: E731
            p, s.pad_live_threshold, s.pad_spoof_threshold).status
        # wrongly accepted photo session (22:08): before / after the challenge
        self.assertIsNot(classify([0.470, 0.546, 0.606]), LivenessStatus.LIVE)
        self.assertIsNot(classify([0.808, 0.910, 0.928]), LivenessStatus.LIVE)
        # live sessions (21:47, 21:52)
        self.assertIs(classify([0.999, 0.999, 0.999]), LivenessStatus.LIVE)
        self.assertIs(classify([0.994, 0.996, 0.999]), LivenessStatus.LIVE)

    def test_score_is_the_lowest_frame(self):
        result = classify_live_probabilities([0.99, 0.97, 0.98], 0.95, 0.35)
        self.assertAlmostEqual(result.score, 0.97)
        self.assertEqual(result.frame_scores, [0.99, 0.97, 0.98])


class FailingModel:
    def analyze(self, image, box):
        raise RuntimeError("boom")


class PassiveCheckerTests(unittest.TestCase):
    frame = CapturedFrame(np.zeros((480, 640, 3), np.uint8), 1, 0.0, (200, 150, 150, 150))

    def test_disabled_checker_is_never_live(self):
        checker = PassiveLivenessChecker(S.with_overrides(pad_enabled=False))
        self.assertFalse(checker.load())
        result = checker.assess([self.frame])
        self.assertIs(result.status, LivenessStatus.UNAVAILABLE)

    def test_unloaded_checker_is_unavailable(self):
        result = PassiveLivenessChecker(S).assess([self.frame])
        self.assertIs(result.status, LivenessStatus.UNAVAILABLE)

    def checker_returning(self, probability):
        checker = PassiveLivenessChecker(S)
        checker.state = "READY"
        checker.live_probability = lambda image, box: probability
        return checker

    def test_identical_frames_cannot_be_live(self):
        image = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        frames = [CapturedFrame(image, i, 0.0, (200, 150, 150, 150)) for i in range(3)]
        result = self.checker_returning(0.99).assess(frames)
        self.assertIs(result.status, LivenessStatus.UNCERTAIN)
        self.assertIn("near-identical", result.detail)

    def test_changing_frames_can_be_live(self):
        rng = np.random.default_rng(0)
        frames = [CapturedFrame(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), i, 0.0,
                                (200, 150, 150, 150)) for i in range(3)]
        self.assertIs(self.checker_returning(0.99).assess(frames).status, LivenessStatus.LIVE)

    def test_model_errors_become_unavailable(self):
        checker = PassiveLivenessChecker(S)
        checker._model, checker.state = FailingModel(), "READY"
        result = checker.assess([self.frame, self.frame])
        self.assertIs(result.status, LivenessStatus.UNAVAILABLE)
        self.assertIn("boom", result.detail)


class YawTests(unittest.TestCase):
    def test_frontal_and_turned(self):
        self.assertAlmostEqual(estimate_yaw_ratio(landmarks_for_yaw(0.0)), 0.0)
        self.assertAlmostEqual(estimate_yaw_ratio(landmarks_for_yaw(0.3)), 0.3)
        self.assertAlmostEqual(estimate_yaw_ratio(landmarks_for_yaw(-0.3)), -0.3)
        self.assertIsNone(estimate_yaw_ratio(None))

    def test_head_roll_does_not_change_yaw(self):
        points = landmarks_for_yaw(0.25)
        angle = math.radians(30)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        rotated = (points - points[0]) @ rotation.T + points[0]
        self.assertAlmostEqual(estimate_yaw_ratio(rotated), 0.25, places=6)


def feed(challenge, yaws, start=0.0, step=0.1, faces=1):
    now = start
    for yaw in yaws:
        now += step
        challenge.update(now, faces if yaw is not None or faces != 1 else 0, yaw)
    return now


class ChallengeSelectionTests(unittest.TestCase):
    def test_both_directions_are_selected_randomly(self):
        rng = random.Random(7)
        picks = Counter(select_challenge_direction(rng, S.challenge_directions)
                        for _ in range(400))
        self.assertEqual(set(picks), {"LEFT", "RIGHT"})
        self.assertGreater(min(picks.values()), 140, picks)   # roughly balanced

    def test_production_session_uses_system_random(self):
        from examora.monitor import ExamSession
        session = ExamSession(S, logger=None, worker=None, landmarks_available=True)
        self.assertIsInstance(session.rng, random.SystemRandom)

    def test_configured_subset_and_invalid_directions(self):
        self.assertEqual(select_challenge_direction(random.Random(1), ("RIGHT",)), "RIGHT")
        self.assertEqual(select_challenge_direction(random.Random(1), ("UP", "LEFT")), "LEFT")
        with self.assertRaises(ValueError):
            select_challenge_direction(random.Random(1), ("UP",))

    def test_remaining_time_counts_down(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        self.assertAlmostEqual(c.remaining(4.0), S.challenge_timeout_seconds - 4.0)
        self.assertEqual(c.remaining(100.0), 0.0)


class ChallengeTests(unittest.TestCase):
    def test_left_turn_passes(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        feed(c, [0.0] * 3 + [0.15, 0.3, 0.32, 0.33] + [0.05] * 3)
        self.assertIs(c.status, ChallengeStatus.PASSED, c.detail)

    def test_right_turn_needs_negative_yaw(self):
        c = HeadTurnChallenge("RIGHT", S, 0.0)
        feed(c, [0.0] * 3 + [-0.3] * 3 + [0.0] * 3)
        self.assertIs(c.status, ChallengeStatus.PASSED)

    def test_wrong_direction_fails(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        feed(c, [0.0] * 3 + [-0.3] * 3)
        self.assertIs(c.status, ChallengeStatus.FAILED)
        self.assertIn("wrong", c.detail)

    def test_yaw_sign_inverts_direction(self):
        c = HeadTurnChallenge("LEFT", S.with_overrides(yaw_sign=-1.0), 0.0)
        feed(c, [0.0] * 3 + [-0.3] * 3 + [0.0] * 3)
        self.assertIs(c.status, ChallengeStatus.PASSED)

    def test_static_face_times_out(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        feed(c, [0.0] * 200)
        self.assertIs(c.status, ChallengeStatus.FAILED)
        self.assertIn("timed out", c.detail)

    def test_must_start_frontal(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        feed(c, [0.3] * 20)   # already turned: never leaves CENTER
        self.assertIs(c.status, ChallengeStatus.CENTER)

    def test_second_face_fails(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        c.update(0.1, 2, 0.0)
        self.assertIs(c.status, ChallengeStatus.FAILED)

    def test_short_face_loss_is_tolerated_long_loss_fails(self):
        c = HeadTurnChallenge("LEFT", S, 0.0)
        now = feed(c, [0.0] * 3)
        now = feed(c, [None] * 5, start=now)          # 0.5 s without a face
        self.assertIs(c.status, ChallengeStatus.TURN)
        feed(c, [None] * 20, start=now)               # 2 s without a face
        self.assertIs(c.status, ChallengeStatus.FAILED)

    def test_without_landmarks_is_unavailable(self):
        c = HeadTurnChallenge("LEFT", S, 0.0, landmarks_available=False)
        self.assertIs(c.status, ChallengeStatus.UNAVAILABLE)
        self.assertTrue(c.finished)


if __name__ == "__main__":
    unittest.main()
