"""ExamSession scheduling / incident tests with a fake worker and a fake clock."""

import random
import unittest

from tests.helpers import FakeWorker, TempDirMixin, make_analysis

from examora.config import DEFAULT_SETTINGS
from examora.events import EventLogger, read_events
from examora.identity import IdentityOutcome, IdentityStatus
from examora.liveness import LivenessResult, LivenessStatus
from examora.monitor import ExamSession, Phase
from examora.worker import IDENTITY_JOB, LIVENESS_JOB

LIVE = LivenessResult(LivenessStatus.LIVE, 0.95, "live")
UNCERTAIN = LivenessResult(LivenessStatus.UNCERTAIN, 0.5, "uncertain")
SPOOF = LivenessResult(LivenessStatus.SPOOF, 0.1, "spoof")
MATCH = IdentityOutcome(IdentityStatus.MATCH, "OK", "match")
MISMATCH = IdentityOutcome(IdentityStatus.MISMATCH, "MISMATCH_CONFIRMED", "mismatch")
ERROR = IdentityOutcome(IdentityStatus.ERROR, "NO_USABLE_FRAME", "error")

GOOD = make_analysis()
NO_FACE = make_analysis(faces=0)
TWO_FACES = make_analysis(faces=2)


class SessionTestBase(TempDirMixin, unittest.TestCase):
    settings = DEFAULT_SETTINGS

    def setUp(self):
        super().setUp()
        self.log_path = self.tmp / "events.csv"
        self.logger = EventLogger(self.log_path, session_id="T", echo=False)
        self.worker = FakeWorker()
        self.session = ExamSession(self.settings, self.logger, self.worker,
                                   landmarks_available=True, rng=random.Random(1))
        self.now = 1000.0

    def tick(self, analysis=GOOD, seconds=0.1, frames=1):
        for _ in range(frames):
            self.now += seconds
            self.session.update(self.now, analysis)

    def events(self):
        return [r["event_type"] for r in read_events(self.log_path)]

    def count(self, event_type):
        return self.events().count(event_type)

    def perform_challenge(self, correct=True):
        """Do the requested head turn (or the opposite one) with landmark yaw values."""
        direction = self.session.challenge.direction
        turned = 0.3 if direction == "LEFT" else -0.3
        if not correct:
            turned = -turned
        for yaw in [0.0] * 3 + [turned] * 3 + [0.0] * 3:
            self.tick(make_analysis(yaw=yaw))

    def pass_pre_exam(self):
        self.tick(frames=12)                         # > initial_stable_seconds
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.perform_challenge()
        self.tick()
        self.worker.complete(liveness=LIVE)          # fresh PAD after the movement
        self.tick()
        self.worker.complete(identity=MATCH)
        self.tick()
        self.assertIs(self.session.phase, Phase.MONITORING)


class StartupTests(SessionTestBase):
    def test_waits_for_models(self):
        self.worker.loading = True
        self.tick(frames=5)
        self.assertIs(self.session.phase, Phase.STARTING)
        self.worker.loading = False
        self.tick()
        self.assertIs(self.session.phase, Phase.PRE_EXAM)
        self.assertEqual(self.count("MODELS_READY"), 1)

    def test_reference_problem_blocks_exam(self):
        self.worker.identity = FakeWorker(identity_ok=False, identity_error="no face in photo",
                                          identity_error_kind="REFERENCE").identity
        self.tick(frames=20)
        self.assertIs(self.session.phase, Phase.SETUP_ERROR)
        self.assertEqual(self.count("REFERENCE_IMAGE_ERROR"), 1)
        self.assertEqual(self.worker.submitted, [])

    def test_pad_unavailable_blocks_exam_by_default(self):
        self.worker.liveness = FakeWorker(pad_ok=False).liveness
        self.tick(frames=20)
        self.assertIs(self.session.phase, Phase.SETUP_ERROR)
        self.assertEqual(self.count("LIVENESS_UNAVAILABLE"), 1)
        self.assertEqual(self.count("EXAM_START_BLOCKED"), 1)

    def test_missing_landmarks_block_exam_because_challenge_is_mandatory(self):
        session = ExamSession(self.settings, self.logger, self.worker,
                              landmarks_available=False, rng=random.Random(1))
        for _ in range(20):
            self.now += 0.1
            session.update(self.now, GOOD)
        self.assertIs(session.phase, Phase.SETUP_ERROR)
        self.assertIn("challenge", session.setup_error.lower())
        self.assertEqual(self.worker.submitted, [])


class PreExamTests(SessionTestBase):
    def test_needs_a_stable_usable_face_before_starting(self):
        self.tick(frames=5)
        self.assertEqual(self.worker.submitted, [])
        self.tick(NO_FACE)
        self.tick(frames=5)
        self.assertEqual(self.worker.submitted, [], "stability timer must restart")
        self.tick(frames=10)
        self.assertEqual(len(self.worker.submitted), 1)
        self.assertEqual(self.worker.submitted[0].kind, LIVENESS_JOB)

    def test_live_pad_still_requires_challenge(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.assertIsNotNone(self.session.challenge, "challenge must start after a LIVE result")
        self.assertEqual(self.count("CHALLENGE_REQUESTED"), 1)
        self.assertIn("mandatory first-validation challenge",
                      read_events(self.log_path)[-1]["details"])
        self.assertIsNotNone(self.session.challenge_prompt(self.now))
        self.assertEqual(len(self.worker.submitted), 1, "no identity job before the challenge")

    def test_full_pass_order_and_5_minute_schedule(self):
        self.pass_pre_exam()
        slot = self.session.schedule.slot
        self.assertEqual(slot.index, 0)
        self.assertAlmostEqual(slot.end - slot.start, 300)
        self.assertAlmostEqual(slot.start, self.now, delta=0.2)   # exam clock starts here
        self.assertTrue(slot.start <= slot.scheduled_at < slot.end)
        events = self.events()
        order = ["VERIFICATION_STARTED", "LIVENESS_PASS", "CHALLENGE_REQUESTED",
                 "CHALLENGE_PASSED", "IDENTITY_MATCH", "VERIFICATION_COMPLETED",
                 "EXAM_START_APPROVED", "MONITORING_STARTED"]
        positions = [events.index(e) for e in order]
        self.assertEqual(positions, sorted(positions), events)
        self.assertEqual(self.count("LIVENESS_PASS"), 2, "PAD before and after the movement")
        self.assertEqual([j.kind for j in self.worker.submitted],
                         [LIVENESS_JOB, LIVENESS_JOB, IDENTITY_JOB])

    def test_post_challenge_checks_use_frames_after_the_movement(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.perform_challenge()
        challenge_end = self.session.run.fresh_after
        self.assertGreater(challenge_end, self.worker.submitted[0].fresh_after)
        self.tick()
        self.assertEqual(self.worker.submitted[-1].fresh_after, challenge_end)
        self.worker.complete(liveness=LIVE)
        self.tick()
        identity_job = self.worker.submitted[-1]
        self.assertEqual(identity_job.kind, IDENTITY_JOB)
        self.assertGreaterEqual(identity_job.fresh_after, challenge_end)

    def test_static_face_cannot_pass_challenge(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.tick(frames=250)                         # 25 s of a frontal, unmoving face
        self.assertEqual(self.count("CHALLENGE_FAILED"), 2)
        self.assertEqual(self.count("EXAM_START_APPROVED"), 0)
        self.assertNotIn(IDENTITY_JOB, [j.kind for j in self.worker.submitted])
        self.assertIs(self.session.phase, Phase.PRE_EXAM)

    def test_wrong_direction_fails_attempt(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.perform_challenge(correct=False)
        self.assertEqual(self.count("CHALLENGE_FAILED"), 1)
        self.assertEqual(self.count("CHALLENGE_REQUESTED"), 2, "second attempt requested")

    def test_uncertain_pad_ends_attempt_without_challenge_or_identity(self):
        self.tick(frames=12)
        self.worker.complete(liveness=UNCERTAIN)
        self.tick()
        self.assertIsNone(self.session.challenge)
        self.assertEqual(self.count("EXAM_START_APPROVED"), 0)
        self.assertEqual(self.count("EXAM_START_BLOCKED"), 1)
        self.assertNotIn(IDENTITY_JOB, [j.kind for j in self.worker.submitted])

    def test_spoof_pad_rejects_attempt(self):
        self.tick(frames=12)
        self.worker.complete(liveness=SPOOF)
        self.tick()
        rows = read_events(self.log_path)
        blocked = [r for r in rows if r["event_type"] == "EXAM_START_BLOCKED"]
        self.assertEqual(blocked[-1]["result"], "FAILED")
        self.assertEqual(self.count("CHALLENGE_REQUESTED"), 0)

    def test_uncertain_after_challenge_blocks(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.perform_challenge()
        self.tick()
        self.worker.complete(liveness=UNCERTAIN)
        self.tick()
        self.assertEqual(self.count("CHALLENGE_PASSED"), 1)
        self.assertEqual(self.count("EXAM_START_APPROVED"), 0)
        self.assertNotIn(IDENTITY_JOB, [j.kind for j in self.worker.submitted])

    def test_face_swap_after_challenge_aborts_run(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        self.perform_challenge()
        self.tick()
        self.tick(NO_FACE, frames=8)                  # 0.8 s gap: face removed / swapped
        self.assertIsNone(self.session.run)
        self.assertEqual(self.count("EXAM_START_APPROVED"), 0)
        completed = [r for r in read_events(self.log_path)
                     if r["event_type"] == "VERIFICATION_COMPLETED"][-1]
        self.assertIn("continuity", completed["details"])

    def test_face_jump_aborts_run(self):
        self.tick(frames=12)
        self.worker.complete(liveness=LIVE)
        self.tick()
        jumped = make_analysis()
        jumped.faces[0].box = (400, 50, 150, 150)     # 350 px away in one frame
        self.tick(jumped)
        self.assertIsNone(self.session.run)
        self.assertEqual(self.count("EXAM_START_APPROVED"), 0)

    def test_second_face_during_run_aborts_and_stale_result_is_ignored(self):
        self.tick(frames=12)
        self.tick(TWO_FACES, frames=10)
        self.assertIsNone(self.session.run)
        self.assertEqual(self.count("EXAM_START_BLOCKED"), 1)
        self.worker.complete(liveness=LIVE)          # result of the aborted run
        self.tick(NO_FACE)
        self.assertEqual(self.count("LIVENESS_PASS"), 0)

    def test_attempts_exhausted_blocks_until_proctor_reset(self):
        for _ in range(self.settings.max_pre_exam_attempts):
            self.tick(frames=12)
            self.worker.complete(liveness=LIVE)
            self.tick()
            self.perform_challenge()
            self.tick()
            self.worker.complete(liveness=LIVE)
            self.tick()
            self.worker.complete(identity=MISMATCH)
            self.tick()
            self.tick(seconds=self.settings.pre_exam_retry_cooldown)
        self.assertIs(self.session.phase, Phase.BLOCKED)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 1)
        submitted = len(self.worker.submitted)
        self.tick(frames=30)
        self.assertEqual(len(self.worker.submitted), submitted, "no runs while blocked")
        self.assertTrue(self.session.proctor_reset(self.now))
        self.assertIs(self.session.phase, Phase.PRE_EXAM)
        self.assertEqual(self.count("PROCTOR_RESET"), 1)


class MonitoringTests(SessionTestBase):
    def setUp(self):
        super().setUp()
        self.pass_pre_exam()

    def run_periodic(self, identity, liveness=LIVE):
        self.worker.complete(liveness=liveness)
        self.tick()
        self.worker.complete(identity=identity)
        self.tick()

    def wait_for_check(self, analysis=GOOD):
        """Tick (one frame per second) until the next scheduled check is due; returns its slot."""
        schedule = self.session.schedule
        slot = schedule.slot
        submitted = len(self.worker.submitted)
        while self.now + 1.0 < slot.next_attempt_at:
            self.tick(analysis, seconds=1.0)
            self.assertEqual(len(self.worker.submitted), submitted, "no check before its time")
        self.tick(analysis, seconds=1.0)
        return slot

    def test_one_random_check_in_each_of_several_intervals(self):
        requested = self.count("CHALLENGE_REQUESTED")
        start = self.session.schedule.exam_start
        offsets = []
        for k in range(6):
            submitted = len(self.worker.submitted)
            slot = self.wait_for_check()
            self.assertEqual(slot.index, k)
            self.assertTrue(start + 300 * k <= slot.scheduled_at < start + 300 * (k + 1))
            self.assertEqual(len(self.worker.submitted), submitted + 1, "exactly one check")
            self.run_periodic(MATCH)
            self.assertEqual(slot.status.value,"PASSED")
            offsets.append(slot.scheduled_at - slot.start)
        self.assertEqual(self.session.schedule.slot.index, 6)
        self.assertGreater(len({round(o) for o in offsets}), 3, "not a fixed time")
        self.assertEqual(self.count("CHALLENGE_REQUESTED"), requested,
                         "a passing scheduled check must not repeat the challenge")
        done = [r for r in read_events(self.log_path) if r["event_type"] == "VERIFICATION_COMPLETED"
                and "interval" in r["details"]]
        self.assertEqual(len(done), 6)
        self.assertIn("at random time", done[0]["details"])

    def test_next_check_time_is_never_shown_or_logged_in_advance(self):
        slot = self.session.schedule.slot
        due = int(slot.scheduled_at - slot.start)
        clock = f"{due // 60:02d}:{due % 60:02d}"
        for _ in range(int(due) - 2):
            self.tick(seconds=1.0)
            text = " ".join(t for t, _ in self.session.status_lines(self.now, GOOD))
            self.assertNotIn("next", text.lower())
            self.assertNotIn(str(due), text)
        self.assertNotIn(clock, self.log_path.read_text(encoding="utf-8"))

    def test_uncertain_scheduled_check_triggers_conditional_challenge(self):
        self.wait_for_check()
        self.worker.complete(liveness=UNCERTAIN)
        self.tick()
        self.assertIsNotNone(self.session.challenge)
        self.assertIn("conditional challenge", read_events(self.log_path)[-1]["details"])

    def test_mismatch_is_confirmed_by_a_second_run_before_review(self):
        slot = self.wait_for_check()
        self.run_periodic(MISMATCH)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 0, "not flagged before confirmation")
        submitted = len(self.worker.submitted)
        self.tick(seconds=self.settings.failed_recheck_seconds + 0.5)
        self.assertEqual(len(self.worker.submitted), submitted + 1, "confirmation run started")
        self.assertIn("confirmation run", [r for r in read_events(self.log_path)
                                           if r["event_type"] == "VERIFICATION_STARTED"][-1]["details"])
        self.run_periodic(MISMATCH)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 1)
        self.assertEqual(slot.status.value,"FAILED")
        self.assertIs(self.session.phase, Phase.MONITORING, "never terminates on its own")
        self.assertEqual(self.session.schedule.slot.index, 1)

    def test_single_mismatch_cleared_by_confirmation_match(self):
        slot = self.wait_for_check()
        self.run_periodic(MISMATCH)
        self.tick(seconds=self.settings.failed_recheck_seconds + 0.5)
        self.run_periodic(MATCH)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 0)
        self.assertEqual(slot.status.value,"PASSED")

    def test_confirmed_failures_in_consecutive_intervals_flagged_once(self):
        for _ in range(2):
            self.wait_for_check()
            self.run_periodic(MISMATCH)
            self.tick(seconds=self.settings.failed_recheck_seconds + 0.5)
            self.run_periodic(MISMATCH)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 1, "repeated failure flagged once")
        self.assertIs(self.session.phase, Phase.MONITORING)

    def test_inconclusive_check_retries_soon_in_the_same_interval(self):
        slot = self.wait_for_check()
        self.run_periodic(ERROR)
        self.assertEqual(self.session.schedule.slot, slot)
        self.assertAlmostEqual(slot.next_attempt_at - self.now,
                               self.settings.inconclusive_recheck_seconds, delta=0.2)
        self.assertEqual(self.count("REVIEW_REQUIRED"), 0)

    def test_no_face_at_check_time_retries_then_records_missed(self):
        unusable = make_analysis(usable=False)
        submitted = len(self.worker.submitted)
        slot = self.wait_for_check(unusable)
        self.tick(unusable, seconds=1.0, frames=120)          # wait + 3 retries
        self.assertEqual(len(self.worker.submitted), submitted, "no model job without a face")
        self.assertEqual(self.count("VERIFICATION_DELAYED"), self.session.schedule.max_attempts)
        self.assertEqual(self.count("VERIFICATION_MISSED"), 1)
        self.assertEqual(slot.status.value,"MISSED")
        self.assertIs(self.session.phase, Phase.MONITORING)
        self.assertEqual(self.session.schedule.slot.index, 1)

    def test_face_returning_during_retries_still_verifies_in_that_interval(self):
        slot = self.wait_for_check(NO_FACE)
        self.tick(NO_FACE, seconds=1.0, frames=12)            # first attempt counted
        self.tick(seconds=1.0, frames=20)                      # face back: retry runs
        self.run_periodic(MATCH)
        self.assertEqual(slot.status.value,"PASSED")
        self.assertEqual(self.count("VERIFICATION_MISSED"), 0)

    def test_second_face_during_check_is_inconclusive_and_retried(self):
        slot = self.wait_for_check()
        self.tick(TWO_FACES, frames=10)
        self.assertIsNone(self.session.run)
        self.assertEqual(slot.status.value,"PENDING")
        self.assertEqual(slot.attempts, 1)

    def test_face_missing_logged_once_and_cleared(self):
        self.tick(NO_FACE, frames=200)            # 20 s
        self.assertEqual(self.count("FACE_MISSING"), 1)
        self.tick(frames=10)
        self.assertEqual(self.count("FACE_DETECTED"), 1)

    def test_brief_absence_is_not_an_incident(self):
        self.tick(NO_FACE, frames=30)             # 3 s < 5 s grace
        self.tick(frames=10)
        self.assertEqual(self.count("FACE_MISSING"), 0)

    def test_multiple_faces_logged_once_and_cleared(self):
        self.tick(TWO_FACES, frames=100)
        self.assertEqual(self.count("MULTIPLE_FACES"), 1)
        self.tick(frames=10)
        self.assertEqual(self.count("MULTIPLE_FACES_CLEARED"), 1)


if __name__ == "__main__":
    unittest.main()
