"""
selfcheck.py
============
Verifies the installed environment WITHOUT a webcam:

  1. configuration is valid and the registered photo exists
  2. DeepFace + ArcFace initialise and embed the registered photo
  3. a test comparison runs (reference vs itself, and vs a second photo)
  4. the passive PAD model (Fasnet) loads and scores a face
  5. the YuNet landmark detector loads and finds landmarks

Missing model weights are downloaded by DeepFace into ~/.deepface/weights.

Run:  python -m examora.selfcheck  [--compare image/test1.jpeg]
Exit code 0 = ArcFace works (PAD / landmark problems are reported as warnings
because the application handles them fail-safe).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from .camera import CapturedFrame
from .config import DEFAULT_SETTINGS, PROJECT_ROOT
from .detection import FaceDetector
from .identity import IdentityVerifier
from .liveness import PassiveLivenessChecker


def _line(status: str, text: str) -> None:
    print(f"[{status:<4}] {text}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Examora environment self-check")
    parser.add_argument("--compare", type=Path, default=PROJECT_ROOT / "image" / "test1.jpeg",
                        help="second photo for a test comparison")
    args = parser.parse_args(argv)
    settings = DEFAULT_SETTINGS
    ok = True

    problems = settings.validate()
    _line("OK" if not problems else "FAIL", "configuration valid" if not problems
          else f"configuration problems: {problems}")
    ok &= not problems
    if not settings.reference_image.is_file():
        _line("FAIL", f"registered photo missing: {settings.reference_image}")
        return 1
    _line("OK", f"registered photo: {settings.reference_image}")

    # ---- ArcFace -------------------------------------------------------------------
    from deepface.commons import backend_utils
    _line("INFO", f"DeepFace backend engine: {backend_utils.get_backend_engine()}")
    verifier = IdentityVerifier(settings)
    started = time.time()
    if not verifier.load():
        _line("FAIL", f"ArcFace initialisation: {verifier.error_kind} {verifier.error}")
        return 1
    _line("OK", f"ArcFace initialised and reference embedded in {time.time() - started:.1f}s")

    reference = cv2.imread(str(settings.reference_image))
    attempt = verifier.compare(reference)
    _line("OK" if attempt.status.value == "MATCH" else "FAIL",
          f"reference vs itself: {attempt.describe()}")
    ok &= attempt.status.value == "MATCH"
    compare_path = args.compare.resolve()
    if compare_path.is_file() and compare_path != settings.reference_image.resolve():
        other = cv2.imread(str(compare_path))
        attempt = verifier.compare(other)
        _line("INFO", f"reference vs {compare_path.name}: {attempt.describe()}")

    # ---- YuNet landmarks -------------------------------------------------------------
    if not settings.yunet_model.is_file():
        try:
            from deepface import DeepFace
            DeepFace.build_model(model_name="yunet", task="face_detector")  # downloads weights
        except Exception as exc:
            _line("WARN", f"YuNet weights could not be downloaded: {exc}")
    detector = FaceDetector(settings)
    # Full resolution: in a downscaled phone photo the face is below min_face_pixels.
    faces = detector.detect(reference)
    if detector.landmarks_available and faces:
        _line("OK", f"YuNet landmarks available; reference yaw ratio {faces[0].yaw_ratio:+.3f} "
                    f"(about 0 = frontal)")
    else:
        _line("WARN", f"landmarks unavailable (detector={detector.backend}, faces={len(faces)}); "
                      "head-turn challenge will report UNAVAILABLE")

    # ---- Passive PAD -----------------------------------------------------------------
    pad = PassiveLivenessChecker(settings)
    if not pad.load():
        _line("WARN", f"passive PAD unavailable: {pad.error} -> exam start will be BLOCKED "
                      "(fail-safe, no bypass)")
    elif faces:
        _line("OK", f"passive PAD loaded: {pad.MODEL_DESCRIPTION}")
        raw = pad.raw_scores(reference, faces[0].box)
        if raw:
            for name, probs in raw.items():
                _line("INFO", f"  {name} raw softmax [class0, class1=real, class2] = "
                              f"[{', '.join(f'{p:.4f}' for p in probs)}]")
        result = pad.assess([CapturedFrame(reference, 1, 0.0, faces[0].box)])
        _line("INFO", f"  PAD verdict on the registered photo: {result.status.value} "
                      f"({result.detail}). A still photo file is not a webcam stream, so this "
                      "only proves the model runs, not that it is accurate.")
    else:
        _line("OK", "passive PAD loaded (no face box available to score)")

    _line("OK" if ok else "FAIL", "self-check finished")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
