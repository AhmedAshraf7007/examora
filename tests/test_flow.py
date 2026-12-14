"""Acceptance / rejection logic of one verification run (examora/flow.py)."""

import itertools
import unittest

from tests.helpers import PROJECT_ROOT  # noqa: F401

from examora.config import DEFAULT_SETTINGS
from examora.flow import PERIODIC, PRE_EXAM, RunResult, Step, VerificationRun
from examora.identity import IdentityOutcome, IdentityStatus
from examora.liveness import ChallengeStatus, LivenessResult, LivenessStatus

LIVE = LivenessResult(LivenessStatus.LIVE, 0.99, "live")
SPOOF = LivenessResult(LivenessStatus.SPOOF, 0.1, "spoof")
UNCERTAIN = LivenessResult(LivenessStatus.UNCERTAIN, 0.6, "uncertain")
UNAVAILABLE = LivenessResult(LivenessStatus.UNAVAILABLE, None, "model error")
MATCH = IdentityOutcome(IdentityStatus.MATCH, "OK", "")
MISMATCH = IdentityOutcome(IdentityStatus.MISMATCH, "MISMATCH_CONFIRMED", "")
ERROR = IdentityOutcome(IdentityStatus.ERROR, "NO_FACE_IN_IMAGE", "")
PASSED, FAILED_C = ChallengeStatus.PASSED, ChallengeStatus.FAILED


def new_run(kind=PRE_EXAM, pad=True, challenge=True, settings=DEFAULT_SETTINGS):
    return VerificationRun(kind, settings, pad_available=pad, challenge_available=challenge,
                           started_at=100.0)


def drive(run, first_pad, challenge=PASSED, post_pad=LIVE, identity=MATCH):
    """Feed results in order for as long as the run asks for them."""
    if run.step is Step.PASSIVE_LIVENESS:
        run.on_liveness(first_pad, 101)
    while run.step is Step.CHALLENGE:
        run.on_challenge(challenge, "detail", 105)
    if run.step is Step.POST_CHALLENGE_LIVENESS:
        run.on_liveness(post_pad, 106)
    if run.step is Step.IDENTITY:
        run.on_identity(identity)
    return run.outcome


class RequiredDecisionLogicTests(unittest.TestCase):
    """The decision table requested for the first validation."""

    def test_live_challenge_match_may_proceed(self):
        outcome = drive(new_run(), LIVE)
        self.assertIs(outcome.result, RunResult.PASSED)
        self.assertEqual(outcome.liveness, "LIVE+CHALLENGE")
        self.assertTrue(outcome.challenge_passed)

    def test_pad_spoof_rejects_attempt_before_challenge(self):
        run = new_run()
        run.on_liveness(SPOOF, 101)
        self.assertIs(run.outcome.result, RunResult.FAILED)
        self.assertEqual(run.challenge_attempts, 0, "no challenge can rescue a spoof")
        self.assertIsNone(run.outcome.identity)

    def test_pad_spoof_after_challenge_rejects(self):
        outcome = drive(new_run(), LIVE, post_pad=SPOOF)
        self.assertIs(outcome.result, RunResult.FAILED)
        self.assertIsNone(outcome.identity)

    def test_uncertain_unavailable_or_error_never_succeed(self):
        for bad in (UNCERTAIN, UNAVAILABLE):
            with self.subTest(first=bad.status):
                outcome = drive(new_run(), bad)
                self.assertIs(outcome.result, RunResult.INCONCLUSIVE)
                self.assertEqual(outcome.challenge_attempts, 0)
                self.assertIsNone(outcome.identity)
            with self.subTest(post=bad.status):
                outcome = drive(new_run(), LIVE, post_pad=bad)
                self.assertIs(outcome.result, RunResult.INCONCLUSIVE)
                self.assertIsNone(outcome.identity)

    def test_regression_photo_session_2026_10_24_2208(self):
        """UNCERTAIN, challenge passed, then LIVE, ArcFace match: was PASSED, must not be."""
        outcome = drive(new_run(), UNCERTAIN, post_pad=LIVE, identity=MATCH)
        self.assertIsNot(outcome.result, RunResult.PASSED)

    def test_challenge_success_alone_never_authorises(self):
        # Every combination of PAD results that is not LIVE/LIVE must not pass,
        # although the challenge always succeeds and ArcFace always matches.
        statuses = (LIVE, SPOOF, UNCERTAIN, UNAVAILABLE)
        for first, post in itertools.product(statuses, statuses):
            outcome = drive(new_run(), first, challenge=PASSED, post_pad=post, identity=MATCH)
            with self.subTest(first=first.status, post=post.status):
                if first is LIVE and post is LIVE:
                    self.assertIs(outcome.result, RunResult.PASSED)
                else:
                    self.assertIsNot(outcome.result, RunResult.PASSED)

    def test_pad_model_missing_blocks_every_run(self):
        for kind in (PRE_EXAM, PERIODIC):
            run = new_run(kind=kind, pad=False)
            self.assertTrue(run.done)
            self.assertIs(run.outcome.result, RunResult.INCONCLUSIVE)


class OrderingTests(unittest.TestCase):
    def test_order_pad_challenge_pad_identity(self):
        run = new_run()
        steps = [run.step, run.on_liveness(LIVE, 101),
                 run.on_challenge(PASSED, "ok", 107.5)]
        self.assertEqual(run.fresh_after, 107.5, "later checks use frames after the movement")
        steps += [run.on_liveness(LIVE, 108), run.on_identity(MATCH)]
        self.assertEqual(steps, [Step.PASSIVE_LIVENESS, Step.CHALLENGE,
                                 Step.POST_CHALLENGE_LIVENESS, Step.IDENTITY, Step.DONE])

    def test_identity_cannot_run_before_liveness_and_challenge(self):
        run = new_run()
        with self.assertRaises(RuntimeError):
            run.on_identity(MATCH)
        run.on_liveness(LIVE, 101)
        with self.assertRaises(RuntimeError):
            run.on_identity(MATCH)
        run.on_challenge(PASSED, "", 102)
        with self.assertRaises(RuntimeError):
            run.on_identity(MATCH)

    def test_arcface_is_not_liveness_evidence(self):
        run = new_run()
        run.on_liveness(LIVE, 101)
        run.on_challenge(PASSED, "", 102)
        run.on_liveness(UNCERTAIN, 103)
        self.assertTrue(run.done, "a perfect ArcFace match would come too late to help")
        self.assertIsNone(run.outcome.identity)

    def test_failed_challenge_twice_rejects(self):
        run = new_run()
        run.on_liveness(LIVE, 101)
        self.assertIs(run.on_challenge(FAILED_C, "timeout", 110), Step.CHALLENGE)
        run.on_challenge(FAILED_C, "wrong way", 120)
        self.assertIs(run.outcome.result, RunResult.FAILED)
        self.assertEqual(run.outcome.challenge_attempts, 2)

    def test_identity_results(self):
        self.assertIs(drive(new_run(), LIVE, identity=MISMATCH).result, RunResult.FAILED)
        self.assertIs(drive(new_run(), LIVE, identity=ERROR).result, RunResult.INCONCLUSIVE)

    def test_no_landmarks_means_no_first_validation(self):
        run = new_run(challenge=False)
        self.assertIs(run.outcome.result, RunResult.INCONCLUSIVE)

    def test_challenge_unavailable_mid_run(self):
        run = new_run()
        run.on_liveness(LIVE, 101)
        run.on_challenge(ChallengeStatus.UNAVAILABLE, "no landmarks", 102)
        self.assertIs(run.outcome.result, RunResult.INCONCLUSIVE)


class ScheduledCheckTests(unittest.TestCase):
    def test_live_goes_straight_to_identity(self):
        outcome = drive(new_run(kind=PERIODIC), LIVE)
        self.assertIs(outcome.result, RunResult.PASSED)
        self.assertEqual(outcome.challenge_attempts, 0)

    def test_spoof_fails_without_challenge(self):
        outcome = drive(new_run(kind=PERIODIC), SPOOF)
        self.assertIs(outcome.result, RunResult.FAILED)
        self.assertEqual(outcome.challenge_attempts, 0)

    def test_uncertain_needs_challenge_and_fresh_live(self):
        outcome = drive(new_run(kind=PERIODIC), UNCERTAIN, post_pad=LIVE)
        self.assertIs(outcome.result, RunResult.PASSED)
        self.assertEqual(outcome.liveness, "LIVE+CHALLENGE(initial UNCERTAIN)")
        for post in (UNCERTAIN, UNAVAILABLE):
            self.assertIs(drive(new_run(kind=PERIODIC), UNCERTAIN, post_pad=post).result,
                          RunResult.INCONCLUSIVE)
        self.assertIs(drive(new_run(kind=PERIODIC), UNCERTAIN, post_pad=SPOOF).result,
                      RunResult.FAILED)

    def test_uncertain_and_challenge_failed(self):
        outcome = drive(new_run(kind=PERIODIC), UNCERTAIN, challenge=FAILED_C)
        self.assertIs(outcome.result, RunResult.FAILED)

    def test_unavailable_is_inconclusive(self):
        self.assertIs(drive(new_run(kind=PERIODIC), UNAVAILABLE).result, RunResult.INCONCLUSIVE)

    def test_without_challenge_on_suspicion(self):
        settings = DEFAULT_SETTINGS.with_overrides(challenge_on_suspicion_during_exam=False)
        outcome = drive(new_run(kind=PERIODIC, settings=settings), UNCERTAIN)
        self.assertIs(outcome.result, RunResult.INCONCLUSIVE)
        self.assertEqual(outcome.challenge_attempts, 0)

    def test_abort(self):
        run = new_run(kind=PERIODIC)
        run.abort("second face")
        self.assertIs(run.outcome.result, RunResult.INCONCLUSIVE)
        self.assertIn("second face", run.outcome.summary())


if __name__ == "__main__":
    unittest.main()
