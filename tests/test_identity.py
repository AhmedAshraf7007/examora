import unittest

import numpy as np

from tests.helpers import TempDirMixin

from examora.config import DEFAULT_SETTINGS
from examora.identity import IdentityAttempt, IdentityStatus, IdentityVerifier, decide_identity

M = IdentityStatus.MATCH
X = IdentityStatus.MISMATCH
E = IdentityStatus.ERROR


def attempts(*statuses):
    reasons = {M: "OK", X: "MISMATCH", E: "NO_FACE_IN_IMAGE"}
    return [IdentityAttempt(i + 1, s, reasons[s], 0.5, 0.68) for i, s in enumerate(statuses)]


class DecideIdentityTests(unittest.TestCase):
    def decide(self, *statuses):
        return decide_identity(attempts(*statuses), total_attempts=3, confirmed_required=2)

    def test_any_match_wins(self):
        self.assertIs(self.decide(X, M).status, M)

    def test_two_genuine_mismatches_confirm(self):
        outcome = self.decide(X, X)
        self.assertIs(outcome.status, X)
        self.assertEqual(outcome.reason, "MISMATCH_CONFIRMED")

    def test_single_mismatch_with_errors_is_not_a_mismatch(self):
        outcome = self.decide(X, E, E)
        self.assertIs(outcome.status, E)
        self.assertEqual(outcome.reason, "MISMATCH_UNCONFIRMED")

    def test_errors_only(self):
        outcome = self.decide(E)
        self.assertIs(outcome.status, E)
        self.assertEqual(outcome.reason, "NO_FACE_IN_IMAGE")

    def test_no_attempts(self):
        self.assertIs(decide_identity([], 3, 2).status, E)


class VerifierErrorTests(TempDirMixin, unittest.TestCase):
    def test_missing_reference_photo_is_a_reference_error(self):
        verifier = IdentityVerifier(DEFAULT_SETTINGS.with_overrides(
            reference_image=self.tmp / "missing.jpg"))
        self.assertFalse(verifier.load())
        self.assertEqual(verifier.state, "FAILED")
        self.assertEqual(verifier.error_kind, "REFERENCE")

    def test_compare_without_model_is_an_error_not_a_mismatch(self):
        verifier = IdentityVerifier(DEFAULT_SETTINGS)
        attempt = verifier.compare(np.zeros((480, 640, 3), np.uint8))
        self.assertIs(attempt.status, E)
        self.assertEqual(attempt.reason, "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
