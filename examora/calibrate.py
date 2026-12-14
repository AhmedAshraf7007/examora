"""
calibrate.py
============
Shows the raw signals the decisions are based on, so thresholds can be tuned
for a specific webcam and room. Nothing is logged and no exam is started.

  * yaw ratio of the face (about 0 = frontal). Turn your head to YOUR left:
    the value should become clearly POSITIVE. If it becomes negative, start
    the application with --yaw-sign -1 (your camera driver mirrors the image).
  * passive PAD live probability, scored about twice per second.

Run:  python -m examora.calibrate      (press Q to quit)
"""

import sys
import time

import cv2

from .camera import Camera
from .config import DEFAULT_SETTINGS
from .detection import ISSUE_MESSAGES, FaceDetector
from .liveness import PassiveLivenessChecker
from .preview import GREEN, RED, WHITE, YELLOW, draw_text


def main() -> int:
    settings = DEFAULT_SETTINGS
    detector = FaceDetector(settings)
    if detector.warning:
        print(f"[WARNING] {detector.warning}")
    print("Loading passive PAD model...")
    pad = PassiveLivenessChecker(settings)
    if not pad.load():
        print(f"[WARNING] passive PAD unavailable: {pad.error}")
    camera = Camera(settings)
    if not camera.open():
        print(f"[ERROR] webcam index {settings.camera_index} could not be opened")
        return 3

    live_probability, last_scored, seq = None, 0.0, 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                if camera.failed:
                    print("[ERROR] webcam stopped delivering frames")
                    return 3
                continue
            seq += 1
            analysis = detector.analyze(frame)
            face = analysis.primary
            now = time.monotonic()
            if pad.available and face is not None and now - last_scored >= 0.5:
                try:
                    live_probability = pad.live_probability(frame, face.box)
                except Exception as exc:
                    print(f"[WARNING] PAD error: {exc}")
                last_scored = now

            display = cv2.flip(frame, 1)
            width = display.shape[1]
            for f in analysis.faces:
                x, y, w, h = f.box
                cv2.rectangle(display, (width - x - w, y), (width - x, y + h),
                              GREEN if analysis.usable else YELLOW, 2)
            yaw = face.yaw_ratio if face is not None else None
            lines = [
                f"faces={analysis.face_count} usable={analysis.usable} "
                f"{ISSUE_MESSAGES.get(analysis.issue, '') if analysis.issue else ''}",
                "yaw ratio: n/a" if yaw is None else
                f"yaw ratio: {yaw * settings.yaw_sign:+.2f}  (turn to YOUR left -> positive; "
                f"needed {settings.challenge_yaw_threshold:.2f})",
                "PAD live probability: n/a" if live_probability is None else
                f"PAD live probability: {live_probability:.3f}  (LIVE >= "
                f"{settings.pad_live_threshold:.2f}, SPOOF <= {settings.pad_spoof_threshold:.2f})",
            ]
            for i, text in enumerate(lines):
                colour = WHITE if i != 2 or live_probability is None else (
                    GREEN if live_probability >= settings.pad_live_threshold else
                    RED if live_probability <= settings.pad_spoof_threshold else YELLOW)
                draw_text(display, text, 10, 28 + 26 * i, colour, width - 20, 0.6, 1)
            draw_text(display, "Calibration only - press Q to quit", 10, display.shape[0] - 12,
                      WHITE, width - 20, 0.5, 1)
            cv2.imshow("Examora calibration", display)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
