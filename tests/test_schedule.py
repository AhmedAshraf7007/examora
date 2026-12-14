"""Random per-interval verification schedule (pure logic, fake clock)."""

import random
import unittest

from tests.helpers import PROJECT_ROOT  # noqa: F401  (adds the project to sys.path)

from examora.config import DEFAULT_SETTINGS
from examora.flow import RunResult
from examora.schedule import (CONFIRM, CONFIRMED_FAILURE, MISSED, PASSED, RETRY,
                              UNCONFIRMED_FAILURE, SlotStatus, VerificationSchedule)

S = DEFAULT_SETTINGS
START = 10_000.0


def run_exam(schedule, intervals, result_for=lambda slot, attempt: RunResult.PASSED):
    """Drive the schedule with a fake clock; returns the moments checks were executed."""
    executed = []
    now = schedule.exam_start
    end = schedule.exam_start + intervals * S.identity_check_interval
    while now < end:
        now += 0.5
        if schedule.due(now):
            slot = schedule.slot
            executed.append((slot.index, now))
            schedule.record(now + 3.0, result_for(slot, slot.attempts), "summary")
    return executed


class ScheduleTests(unittest.TestCase):
    def test_exactly_one_check_per_interval_at_a_random_time_inside_it(self):
        schedule = VerificationSchedule(S, START)               # real SystemRandom
        executed = run_exam(schedule, 24)                        # a 2-hour exam
        self.assertEqual([i for i, _ in executed], list(range(24)))
        for index, at in executed:
            low = START + index * 300
            self.assertGreaterEqual(at, low)
            self.assertLess(at, low + 300 - S.verification_end_margin_seconds + 0.5)
        self.assertTrue(all(s.status is SlotStatus.PASSED for s in schedule.completed))

    def test_times_are_not_fixed_and_cover_the_whole_interval(self):
        offsets = []
        for _ in range(200):
            schedule = VerificationSchedule(S, START)
            for _ in range(5):
                slot = schedule.slot
                offsets.append(slot.scheduled_at - slot.start)
                schedule.record(slot.scheduled_at + 3, RunResult.PASSED, "")
        self.assertGreater(len({round(o) for o in offsets}), 200, "times must vary")
        self.assertLess(min(offsets), 40)
        self.assertGreater(max(offsets), 250)
        first_half = sum(1 for o in offsets if o < 150) / len(offsets)
        self.assertAlmostEqual(first_half, 0.5, delta=0.1)     # roughly uniform

    def test_intervals_are_independent_and_sessions_differ(self):
        a = run_exam(VerificationSchedule(S, START), 6)
        b = run_exam(VerificationSchedule(S, START), 6)
        self.assertNotEqual([t for _, t in a], [t for _, t in b])

    def test_default_generator_is_the_operating_system_one(self):
        self.assertIsInstance(VerificationSchedule(S, START).rng, random.SystemRandom)

    def test_min_gap_after_exam_start_and_after_previous_check(self):
        for _ in range(300):
            schedule = VerificationSchedule(S, START)
            self.assertGreaterEqual(schedule.slot.scheduled_at - START,
                                    S.verification_min_gap_seconds)

    def test_no_face_retries_with_fixed_short_delay_then_missed(self):
        schedule = VerificationSchedule(S, START, random.Random(3))
        slot = schedule.slot
        at = drawn = slot.scheduled_at
        actions = []
        for _ in range(schedule.max_attempts):
            self.assertTrue(schedule.due(at))
            actions.append(schedule.record(at, RunResult.INCONCLUSIVE, "no face"))
            self.assertEqual(slot.scheduled_at, drawn, "a retry never re-draws the time")
            at += S.inconclusive_recheck_seconds
        self.assertEqual(actions, [RETRY] * (schedule.max_attempts - 1) + [MISSED])
        self.assertIs(slot.status, SlotStatus.MISSED)
        self.assertEqual(schedule.slot.index, 1)

    def test_retry_is_not_due_before_its_delay(self):
        schedule = VerificationSchedule(S, START, random.Random(3))
        at = schedule.slot.scheduled_at
        schedule.record(at, RunResult.INCONCLUSIVE, "")
        self.assertFalse(schedule.due(at + S.inconclusive_recheck_seconds - 0.1))
        self.assertTrue(schedule.due(at + S.inconclusive_recheck_seconds))

    def test_failure_needs_a_confirmation_run(self):
        schedule = VerificationSchedule(S, START, random.Random(3))
        at = schedule.slot.scheduled_at
        self.assertEqual(schedule.record(at, RunResult.FAILED, "mismatch"), CONFIRM)
        self.assertTrue(schedule.awaiting_confirmation)
        self.assertFalse(schedule.due(at + S.failed_recheck_seconds - 0.1))
        self.assertEqual(schedule.record(at + S.failed_recheck_seconds, RunResult.FAILED, "x"),
                         CONFIRMED_FAILURE)
        self.assertIs(schedule.completed[-1].status, SlotStatus.FAILED)

    def test_unconfirmed_failure_followed_by_match_passes(self):
        schedule = VerificationSchedule(S, START, random.Random(3))
        at = schedule.slot.scheduled_at
        schedule.record(at, RunResult.FAILED, "mismatch")
        self.assertEqual(schedule.record(at + 10, RunResult.PASSED, ""), PASSED)
        self.assertIs(schedule.completed[-1].status, SlotStatus.PASSED)

    def test_failure_whose_confirmation_cannot_run_is_still_flagged(self):
        schedule = VerificationSchedule(S, START, random.Random(3))
        at = schedule.slot.scheduled_at
        schedule.record(at, RunResult.FAILED, "mismatch")
        actions = [schedule.record(at + 10 * i, RunResult.INCONCLUSIVE, "no face")
                   for i in range(1, schedule.max_attempts)]
        self.assertEqual(actions[-1], UNCONFIRMED_FAILURE)

    def test_overrun_into_next_interval_still_one_random_check_there(self):
        schedule = VerificationSchedule(S, START, random.Random(5))
        finished = START + 300 + 20                      # slot 0 finished 20 s into slot 1
        schedule.record(finished, RunResult.PASSED, "")
        slot = schedule.slot
        self.assertEqual(slot.index, 1)
        self.assertGreaterEqual(slot.scheduled_at, finished + S.verification_min_gap_seconds)
        self.assertLess(slot.scheduled_at, START + 600 - S.verification_end_margin_seconds)

    def test_whole_interval_skipped_is_recorded_as_missed(self):
        schedule = VerificationSchedule(S, START, random.Random(5))
        schedule.record(START + 700, RunResult.PASSED, "")   # slot 0 ended in interval 3
        self.assertEqual([s.index for s in schedule.skipped], [1])
        self.assertIs(schedule.skipped[0].status, SlotStatus.MISSED)
        self.assertEqual(schedule.slot.index, 2)

    def test_mixed_results_keep_one_slot_per_interval(self):
        rng = random.Random(11)
        script = [RunResult.PASSED, RunResult.INCONCLUSIVE, RunResult.FAILED]
        executed = run_exam(VerificationSchedule(S, START, random.Random(2)), 30,
                            lambda slot, attempt: rng.choice(script))
        indices = [i for i, _ in executed]
        self.assertEqual(sorted(set(indices)), list(range(30)), "every interval checked")
        for index in set(indices):
            self.assertLessEqual(indices.count(index), 1 + S.verification_max_retries)


if __name__ == "__main__":
    unittest.main()
