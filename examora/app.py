"""
app.py
======
Application entry point: parses options, checks prerequisites, opens the
webcam, starts the background worker and runs the preview loop.

Main thread                                 Worker thread (exactly one)
-----------                                 ---------------------------
read frame -> fast face detection           loads ArcFace + passive PAD once
publish usable frames to FrameStore ------> takes fresh frames from FrameStore
ExamSession.update() (decisions, logging)   runs PAD / ArcFace jobs (slow)
draw preview, handle keys          <------- posts JobResults

ExamSession runs the pre-exam verification (Module A), then hands over to the
proctoring controller (proctoring/controller.py), which runs Modules B-E during
the exam. The same camera frame is passed to it once per loop and shared with
the phone-detection and eye-tracking threads; no second camera is ever opened.
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

# Reduce TensorFlow start-up noise in case a TensorFlow backend is ever installed.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402

from .camera import Camera, FrameStore  # noqa: E402
from .config import DEFAULT_SETTINGS, Settings  # noqa: E402
from .detection import FaceDetector  # noqa: E402
from .events import EventLogger, EventType  # noqa: E402
from .monitor import ExamSession, Phase  # noqa: E402
from .preview import render  # noqa: E402
from .worker import VerificationWorker  # noqa: E402

WINDOW_NAME = "Examora - Student Verification"


def build_settings(argv: Optional[List[str]] = None) -> Settings:
    parser = argparse.ArgumentParser(description="Examora student face verification")
    parser.add_argument("--reference", type=Path, help="registered student photo")
    parser.add_argument("--camera", type=int, help="webcam index (default 0)")
    parser.add_argument("--interval", type=float,
                        help="interval length in seconds; one identity check at a random, "
                             "undisclosed moment in each (default 300)")
    parser.add_argument("--log-file", type=Path, help="CSV event log path")
    parser.add_argument("--no-pad", action="store_true",
                        help="disable passive anti-spoofing (for testing the fail-safe: the "
                             "exam can then never start)")
    parser.add_argument("--yaw-sign", type=float, choices=(1.0, -1.0),
                        help="-1 if your camera driver already mirrors the image")
    parser.add_argument("--no-phone", action="store_true", help="disable mobile phone detection")
    parser.add_argument("--no-gaze", action="store_true", help="disable eye tracking")
    args = parser.parse_args(argv)

    changes = {}
    if args.reference is not None:
        changes["reference_image"] = args.reference.resolve()
    if args.camera is not None:
        changes["camera_index"] = args.camera
    if args.interval is not None:
        changes["identity_check_interval"] = args.interval
    if args.log_file is not None:
        changes["log_file"] = args.log_file.resolve()
    if args.no_pad:
        changes["pad_enabled"] = False
    if args.yaw_sign is not None:
        changes["yaw_sign"] = args.yaw_sign
    if args.no_phone:
        changes["phone_detection_enabled"] = False
    if args.no_gaze:
        changes["gaze_tracking_enabled"] = False
    return DEFAULT_SETTINGS.with_overrides(**changes)


def main(argv: Optional[List[str]] = None) -> int:
    settings = build_settings(argv)
    logger = EventLogger(settings.log_file)
    print(f"Event log: {settings.log_file}")

    problems = settings.validate()
    if problems:
        for problem in problems:
            logger.log(EventType.CONFIG_ERROR, problem, "FAILED")
        return 2
    if not settings.reference_image.is_file():
        logger.log(EventType.REFERENCE_IMAGE_ERROR,
                   f"registered photo not found: {settings.reference_image}", "FAILED")
        return 2

    try:
        detector = FaceDetector(settings)
    except RuntimeError as exc:
        logger.log(EventType.MODEL_INIT_FAILED, str(exc), "FAILED")
        return 2

    camera = Camera(settings)
    if not camera.open():
        logger.log(EventType.CAMERA_ERROR,
                   f"webcam index {settings.camera_index} could not be opened "
                   "(in use by another app, no permission, or wrong index)", "FAILED")
        return 3

    logger.log(EventType.SESSION_STARTED,
               f"reference={settings.reference_image.name}; detector={detector.backend}; "
               f"check interval={settings.identity_check_interval:.0f}s; "
               f"PAD {'enabled' if settings.pad_enabled else 'DISABLED'}")
    if detector.warning:
        logger.log(EventType.DETECTOR_FALLBACK, detector.warning)

    frames = FrameStore()
    stop_event = threading.Event()
    worker = VerificationWorker(settings, frames, stop_event)
    session = ExamSession(settings, logger, worker, detector.landmarks_available,
                         stop_event=stop_event)
    worker.start()
    session.start()

    stop_reason = "user pressed Q / closed the window"
    invalid_streak = 0
    debug = False
    exit_code = 0
    try:
        cv2.namedWindow(WINDOW_NAME)
        while True:
            ok, frame = camera.read()
            if not ok:
                if camera.failed:
                    stop_reason = "webcam stopped delivering frames"
                    logger.log(EventType.CAMERA_ERROR, stop_reason, "FAILED", phase=session.phase_name)
                    exit_code = 3
                    break
                time.sleep(0.03)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue

            now = time.monotonic()
            analysis = detector.analyze(frame)
            if not analysis.valid:
                invalid_streak += 1
                if invalid_streak == 30:  # log once per streak, not per frame
                    logger.log(EventType.INVALID_FRAME, "camera is delivering invalid frames",
                               phase=session.phase_name)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue
            invalid_streak = 0

            frames.publish(frame, analysis.primary.box if analysis.usable else None, now)
            session.update(now, analysis, frame)
            if session.phase is Phase.TERMINATED:
                stop_reason = f"exam terminated: {session.termination_reason}"
                break

            debug_text = None
            if debug:
                face = analysis.primary
                yaw = face.yaw_ratio if face is not None else None
                yaw_text = "n/a" if yaw is None else f"{yaw:+.2f}"
                debug_text = (f"detector={detector.backend} yaw={yaw_text} "
                              f"PAD={worker.liveness.state} worker_busy={worker.busy} "
                              f"{session.debug_text()}")
            lines = session.status_lines(now, analysis)
            cv2.imshow(WINDOW_NAME, render(frame, analysis, lines,
                                           session.challenge_prompt(now), debug_text,
                                           session.alerts(now)))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("d"), ord("D")):
                debug = not debug
            if key in (ord("r"), ord("R")) and session.phase is Phase.BLOCKED:
                session.proctor_reset(now)
            try:  # window closed with the X button
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        stop_reason = "keyboard interrupt"
    finally:
        stop_event.set()
        worker.join(timeout=3)   # daemon thread: it cannot block exit anyway
        session.stop(timeout=2)  # close open incidents, stop module threads, release models
        camera.release()
        cv2.destroyAllWindows()
        logger.log(EventType.SESSION_ENDED,
                   f"{stop_reason}; phase at exit: {session.phase.value}; "
                   f"checks completed: {session.checks_completed}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
