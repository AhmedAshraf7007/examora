"""
Optional integration tests. Skipped unless explicitly enabled because they need
model weights (possibly downloaded on first use) or a physical webcam.

    $env:EXAMORA_RUN_MODEL_TESTS = "1"     # DeepFace ArcFace + Fasnet + YuNet
    $env:EXAMORA_RUN_WEBCAM_TESTS = "1"    # opens camera index 0
    python -m unittest tests.test_optional_hardware -v
"""

import os
import unittest

import cv2

from tests.helpers import PROJECT_ROOT  # noqa: F401

from examora.camera import Camera, CapturedFrame
from examora.config import DEFAULT_SETTINGS
from examora.detection import FaceDetector, is_valid_frame
from examora.identity import IdentityStatus, IdentityVerifier
from examora.liveness import LivenessStatus, PassiveLivenessChecker

RUN_MODELS = os.environ.get("EXAMORA_RUN_MODEL_TESTS") == "1"
RUN_WEBCAM = os.environ.get("EXAMORA_RUN_WEBCAM_TESTS") == "1"


@unittest.skipUnless(RUN_MODELS, "set EXAMORA_RUN_MODEL_TESTS=1 to run model tests")
class ModelTests(unittest.TestCase):
    def test_arcface_matches_reference_with_itself(self):
        verifier = IdentityVerifier(DEFAULT_SETTINGS)
        self.assertTrue(verifier.load(), verifier.error)
        attempt = verifier.compare(cv2.imread(str(DEFAULT_SETTINGS.reference_image)))
        self.assertIs(attempt.status, IdentityStatus.MATCH)
        self.assertLess(attempt.distance, 0.05)

    def test_pad_and_landmarks_produce_a_real_result(self):
        detector = FaceDetector(DEFAULT_SETTINGS)
        self.assertTrue(detector.landmarks_available, detector.warning)
        image = cv2.imread(str(DEFAULT_SETTINGS.reference_image))
        faces = detector.detect(image)
        self.assertEqual(len(faces), 1)
        self.assertLess(abs(faces[0].yaw_ratio), DEFAULT_SETTINGS.frontal_yaw_max)
        checker = PassiveLivenessChecker(DEFAULT_SETTINGS)
        self.assertTrue(checker.load(), checker.error)
        result = checker.assess([CapturedFrame(image, 1, 0.0, faces[0].box)])
        # Accuracy is not asserted: only that a genuine model score was produced.
        self.assertIsNot(result.status, LivenessStatus.UNAVAILABLE)
        self.assertTrue(0.0 <= result.score <= 1.0)


@unittest.skipUnless(RUN_WEBCAM, "set EXAMORA_RUN_WEBCAM_TESTS=1 to run webcam tests")
class WebcamTests(unittest.TestCase):
    def test_camera_delivers_valid_frames(self):
        camera = Camera(DEFAULT_SETTINGS)
        self.assertTrue(camera.open(), "webcam could not be opened")
        try:
            frames = [camera.read() for _ in range(10)]
        finally:
            camera.release()
        self.assertTrue(any(ok and is_valid_frame(frame) for ok, frame in frames))


if __name__ == "__main__":
    unittest.main()
