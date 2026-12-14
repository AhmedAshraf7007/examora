"""
behaviourtest.py
================
Live, stand-alone test of the behaviour modules WITHOUT the exam flow
(no ArcFace, no PAD, no event log, nothing saved). Uses the same modules,
threads and decision logic as the application, with its own preview window.

  python -m examora.behaviourtest --feature phone   mobile phone detection only
  python -m examora.behaviourtest --feature gaze    eye tracking only
  python -m examora.behaviourtest                   both

Shown on screen: phone boxes and confidences, the per-frame gaze direction,
the raw gaze features, the off-screen timer and the warning banners exactly as
the exam would show them. Press Q to quit, C to re-calibrate the gaze baseline.
"""

import argparse
import sys
import threading
import time

import cv2

from .proctoring.frames import AnalyserThread, LatestFrame
from .camera import Camera
from .config import DEFAULT_SETTINGS
from .gaze import GazeCalibrator, GazeEstimator, GazeTracker, classify_gaze
from .phone import PhoneDetector, PhoneTracker
from .preview import GRAY, GREEN, RED, WHITE, YELLOW, _draw_alerts, draw_text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Live test of phone detection / eye tracking")
    parser.add_argument("--feature", choices=("phone", "gaze", "both"), default="both")
    parser.add_argument("--camera", type=int, default=DEFAULT_SETTINGS.camera_index)
    args = parser.parse_args(argv)
    settings = DEFAULT_SETTINGS.with_overrides(camera_index=args.camera)

    frames, stop = LatestFrame(), threading.Event()
    frames.wanted = True
    phone_thread = gaze_thread = None
    if args.feature in ("phone", "both"):
        phone_thread = AnalyserThread("PhoneDetection", PhoneDetector(settings), frames,
                                      settings.phone_interval_seconds, stop)
    if args.feature in ("gaze", "both"):
        gaze_thread = AnalyserThread("EyeTracking", GazeEstimator(settings), frames,
                                     settings.gaze_interval_seconds, stop)
    threads = [t for t in (phone_thread, gaze_thread) if t is not None]
    print("Loading models...")
    for t in threads:
        t.start()
    for t in threads:
        t.loaded.wait()
        if not t.model.available:
            print(f"[ERROR] {t.name}: {t.model.error}")
            stop.set()
            return 2
        print(f"[OK] {t.name}: {t.model.MODEL_DESCRIPTION}")
        t.active.set()

    camera = Camera(settings)
    if not camera.open():
        print(f"[ERROR] webcam index {settings.camera_index} could not be opened")
        stop.set()
        return 3

    phone_tracker, gaze_tracker = PhoneTracker(settings), GazeTracker(settings)
    calibrator, baseline = GazeCalibrator(settings), None
    detections, features, direction = [], None, "-"
    phone_count = gaze_count = 0
    print("Look at the screen normally for the first few seconds (gaze calibration).")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                if camera.failed:
                    print("[ERROR] webcam stopped delivering frames")
                    return 3
                continue
            now = time.monotonic()
            frames.put(frame, now)

            if phone_thread is not None:
                for stamp, detections in phone_thread.drain():
                    event = phone_tracker.update(stamp, detections)
                    if event == "opened":
                        phone_count += 1
                        print(f"[PHONE_DETECTED] #{phone_count} peak "
                              f"{phone_tracker.peak_confidence:.2f}")
                    elif event in ("hidden", "resumed"):
                        print(f"  phone {event} (same event, no new warning)")
                    elif event == "closed":
                        print(f"[PHONE_CLEARED] duration {phone_tracker.duration:.1f}s, "
                              f"{phone_tracker.reappearances} re-appearance(s) merged")
            if gaze_thread is not None:
                for stamp, features in gaze_thread.drain():
                    if baseline is None:
                        baseline = calibrator.add(stamp, features)
                        if baseline is not None:
                            print(f"[GAZE_CALIBRATED] {baseline.describe()}")
                        continue
                    direction = classify_gaze(features, baseline, settings)
                    event = gaze_tracker.update(stamp, direction)
                    if event == "opened":
                        gaze_count += 1
                        print(f"[GAZE_AWAY] #{gaze_count} {gaze_tracker.direction} "
                              f"{gaze_tracker.elapsed(stamp):.1f}s")
                    elif event == "closed":
                        print(f"[GAZE_RETURNED] {gaze_tracker.last_direction} "
                              f"{gaze_tracker.last_duration:.1f}s ({gaze_tracker.breakdown()})")

            display = cv2.flip(frame, 1)
            width, height = display.shape[1], display.shape[0]
            for d in detections:
                x, y, w, h = d.box
                cv2.rectangle(display, (width - x - w, y), (width - x, y + h), RED, 2)
                draw_text(display, f"phone {d.confidence:.2f}", width - x - w, max(15, y - 6),
                          RED, 200, 0.5, 1)

            lines = []
            if phone_thread is not None:
                lines.append((f"PHONE: {len(detections)} box(es) | {phone_tracker.state} "
                              f"{phone_tracker.candidate_hits}/{settings.phone_confirm_hits} "
                              f"hits | {phone_thread.inference_ms:.0f} ms | incidents "
                              f"{phone_count}", RED if detections else GREEN))
            if gaze_thread is not None:
                if baseline is None:
                    lines.append(("GAZE: calibrating - look at the screen", YELLOW))
                else:
                    timer = (f" | off-screen {gaze_tracker.elapsed(now):.1f}s / "
                             f"{gaze_tracker.thresholds[gaze_tracker.direction]:.0f}s"
                             if gaze_tracker.active else "")
                    lines.append((f"GAZE: {direction}{timer} | {gaze_thread.inference_ms:.0f} ms"
                                  f" | incidents {gaze_count}",
                                  GREEN if direction == "CENTER" else YELLOW))
                if features is not None and features.face_found:
                    lines.append((f"yaw {features.head_yaw:+.2f} iris {features.iris_h:+.3f} "
                                  f"pitch {features.head_pitch:.2f} eye_v {features.eye_v:+.2f} "
                                  f"blink {features.blink:.2f}", GRAY))
            for i, (text, colour) in enumerate(lines):
                draw_text(display, text, 10, 24 + 24 * i, colour, width - 20, 0.55, 1)

            alerts = []
            if phone_tracker.warning_active:
                alerts.append("MOBILE PHONE DETECTED - PUT IT AWAY - INCIDENT RECORDED")
            if gaze_tracker.incident_open:
                alerts.append(f"LOOKING {gaze_tracker.direction} ({gaze_tracker.elapsed(now):.0f}s)"
                              " - INCIDENT RECORDED")
            if alerts:
                _draw_alerts(display, alerts)
            draw_text(display, "Test only, nothing is saved | Q: quit | C: recalibrate gaze",
                      10, height - 12, WHITE, width - 20, 0.45, 1)
            cv2.imshow("Examora behaviour test", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                calibrator, baseline, direction = GazeCalibrator(settings), None, "-"
                gaze_tracker.reset()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2)
        for t in threads:
            t.model.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
