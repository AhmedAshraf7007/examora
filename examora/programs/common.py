"""
programs/common.py
==================
What Program 1 (pre_exam.py) and Program 2 (exam_proctoring.py) share: the
command-line settings, the exit codes, the per-frame AI pipeline (FrameProcessor,
independent of the frame source) and the camera loop - the same loop as app.py
(one webcam, face detection on every frame, ExamSession, preview window).
The FastAPI server (examora/api) feeds browser frames into the same FrameProcessor.

The loop ends as soon as `finished()` says the program's job is done, and
ALWAYS releases the webcam, the model worker thread, the module threads and the
preview window before returning. `Devices` lets the tests replace the camera,
detector, model worker and GUI.
"""

import argparse
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2

from ..camera import Camera, FrameStore
from ..config import DEFAULT_SETTINGS, PROJECT_ROOT, Settings
from ..detection import ISSUE_MESSAGES, FaceDetector
from ..events import EventLogger, EventType
from ..monitor import ExamSession, Phase
from ..preview import render
from ..single_instance import SingleInstance
from ..worker import VerificationWorker

# Process exit codes (also printed in the JSON result line)
EXIT_OK = 0              # Program 1: verified = True | Program 2: stopped normally
EXIT_NOT_VERIFIED = 1    # Program 1: verification not passed (verified = False)
EXIT_CAMERA = 3          # the webcam could not be opened / stopped working
EXIT_ALREADY_RUNNING = 5 # another Examora camera program is running on this computer
EXIT_TERMINATED = 6      # Program 2: the exam was terminated (multiple faces for 10 s)
EXIT_SETUP = 7           # models / registered photo / configuration unusable

LOCK_DIR = PROJECT_ROOT / "logs"


@dataclass
class Devices:
    camera: type = Camera
    detector: type = FaceDetector
    worker: type = VerificationWorker
    gui: object = cv2
    settings_overrides: Dict[str, object] = field(default_factory=dict)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference", type=Path, help="registered student photo")
    parser.add_argument("--camera", type=int, help="webcam index (default 0)")
    parser.add_argument("--log-file", type=Path, help="CSV event log path")
    parser.add_argument("--yaw-sign", type=float, choices=(1.0, -1.0),
                        help="-1 if your camera driver already mirrors the image")


def settings_from_args(args, devices: Devices, **extra) -> Settings:
    changes = dict(extra)
    if args.reference is not None:
        changes["reference_image"] = args.reference.resolve()
    if args.camera is not None:
        changes["camera_index"] = args.camera
    if args.log_file is not None:
        changes["log_file"] = args.log_file.resolve()
    if args.yaw_sign is not None:
        changes["yaw_sign"] = args.yaw_sign
    changes.update(devices.settings_overrides)
    return DEFAULT_SETTINGS.with_overrides(**changes)


def camera_lock() -> SingleInstance:
    """Only one Examora camera program (Program 1 or 2) at a time on this computer."""
    return SingleInstance("examora_camera", LOCK_DIR)


def check_settings(settings: Settings, logger: EventLogger) -> Optional[int]:
    problems = settings.validate()
    for problem in problems:
        logger.log(EventType.CONFIG_ERROR, problem, "FAILED")
    if problems:
        return EXIT_SETUP
    if not settings.reference_image.is_file():
        logger.log(EventType.REFERENCE_IMAGE_ERROR,
                   f"registered photo not found: {settings.reference_image}", "FAILED")
        return EXIT_SETUP
    return None


def setup_error(session: ExamSession) -> Optional[Tuple[str, int]]:
    if session.phase is Phase.SETUP_ERROR:
        return f"setup error: {session.setup_error}", EXIT_SETUP
    return None


class SetupError(RuntimeError):
    """The settings or the registered photo are unusable (frame-fed processors)."""


def require_settings(settings: Settings, logger: EventLogger) -> None:
    """check_settings() for the frame-fed processors: raises SetupError instead of a code."""
    if check_settings(settings, logger) is not None:
        problems = settings.validate() or [f"registered photo not found: {settings.reference_image}"]
        raise SetupError("; ".join(problems))


def session_view(session: ExamSession, analysis, now: float) -> Dict[str, object]:
    """What the preview window shows for this frame, as plain data (for the website):
    the same status lines, challenge instruction and warning banners."""
    lines = session.status_lines(now, analysis)
    prompt = session.challenge_prompt(now)
    issue = analysis.issue if analysis.face_count == 1 or not analysis.valid else None
    return {
        "phase": session.phase.value,
        "face_count": analysis.face_count,
        "face_detected": analysis.face_count > 0,
        "image_issue": issue,
        "image_issue_message": ISSUE_MESSAGES.get(issue) if issue else None,
        "status_message": lines[0][0],
        "status_level": lines[0][1],
        "verification_message": lines[1][0],
        "challenge": None if prompt is None else {"instruction": prompt[0],
                                                  "direction": prompt[1]},
        "alerts": list(session.alerts(now)),
    }


Finished = Callable[[ExamSession, float], Optional[Tuple[str, int]]]
SessionFactory = Callable[[object, bool, threading.Event], ExamSession]
Banner = Callable[[ExamSession], Optional[str]]


@dataclass
class LoopResult:
    session: Optional[ExamSession]
    reason: str
    exit_code: int
    quit_by_user: bool = False
    last_frame: object = None     # last frame shown (kept in memory only, never saved)


class FrameProcessor:
    """
    The AI processing of ONE stream of frames, separated from where the frames come
    from. The webcam loop below (CLI programs) and the FastAPI server (frames sent
    by the browser) both feed frames into it; neither the models nor the session
    rules know the difference.

        processor = FrameProcessor(settings, logger, devices, make_session)  # face detector
        processor.start()                       # model worker + module threads start loading
        analysis = processor.process(frame, time.monotonic())   # every frame (BGR ndarray)
        processor.stop()                        # releases the worker, threads and models

    Per frame (exactly what the camera loop always did): fast face detection, the
    usable frame is published for the model worker, `frame_hook` (evidence buffer),
    then ExamSession.update(). Not thread-safe: call it from one thread at a time.
    """

    def __init__(self, settings: Settings, logger: EventLogger, devices: Devices,
                 make_session: SessionFactory,
                 frame_hook: Optional[Callable[..., None]] = None):
        self.settings = settings
        self.logger = logger
        self.devices = devices
        self.make_session = make_session
        self.frame_hook = frame_hook
        self.detector = devices.detector(settings)   # RuntimeError: no face detector at all
        self.frames: Optional[FrameStore] = None
        self.stop_event = threading.Event()
        self.worker = None
        self.session: Optional[ExamSession] = None
        self.invalid_streak = 0
        self.frames_processed = 0
        self.stopped = False

    def start(self) -> ExamSession:
        """Create the model worker and the session and start loading the models."""
        self.frames = FrameStore()
        self.worker = self.devices.worker(self.settings, self.frames, self.stop_event)
        self.session = self.make_session(self.worker, self.detector.landmarks_available,
                                         self.stop_event)
        self.worker.start()
        self.session.start()
        return self.session

    def process(self, frame, now: Optional[float] = None):
        """Run the existing per-frame pipeline on one BGR frame; returns its FrameAnalysis
        (`analysis.valid` is False for an empty / malformed frame, which is skipped)."""
        now = time.monotonic() if now is None else now
        session = self.session
        analysis = self.detector.analyze(frame)
        if not analysis.valid:
            self.invalid_streak += 1
            if self.invalid_streak == 30:  # log once per streak, not per frame
                self.logger.log(EventType.INVALID_FRAME, "camera is delivering invalid frames",
                                phase=session.phase_name)
            return analysis
        self.invalid_streak = 0
        self.frames_processed += 1
        self.frames.publish(frame, analysis.primary.box if analysis.usable else None, now)
        if self.frame_hook is not None:
            self.frame_hook(frame, analysis, now)
        session.update(now, analysis, frame)
        return analysis

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the model worker and the module threads and release their models."""
        if self.stopped:
            return
        self.stopped = True
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=3)       # daemon thread: it cannot block exit anyway
        if self.session is not None:
            self.session.stop(timeout=timeout)  # close open incidents, stop module threads


def run_camera_session(settings: Settings, logger: EventLogger, devices: Devices,
                       make_session: SessionFactory, finished: Finished, window: str,
                       banner: Optional[Banner] = None,
                       quit_code: Callable[[ExamSession], int] = lambda s: EXIT_OK,
                       frame_hook: Optional[Callable[..., None]] = None) -> LoopResult:
    """Run the camera loop until `finished` returns (reason, exit code) or the user
    quits (Q / closing the window: exit code from `quit_code`). Keys: Q quit,
    D debug overlay, R proctor retry while BLOCKED. `frame_hook(frame, analysis, now)`
    receives every camera frame before the session processes it (Program 2's
    evidence buffer). Everything is released before this returns."""
    gui = devices.gui
    try:
        processor = FrameProcessor(settings, logger, devices, make_session, frame_hook)
    except RuntimeError as exc:
        logger.log(EventType.MODEL_INIT_FAILED, str(exc), "FAILED")
        return LoopResult(None, str(exc), EXIT_SETUP)
    detector = processor.detector
    camera = devices.camera(settings)
    if not camera.open():
        logger.log(EventType.CAMERA_ERROR,
                   f"webcam index {settings.camera_index} could not be opened "
                   "(in use by another app, no permission, or wrong index)", "FAILED")
        return LoopResult(None, "webcam could not be opened", EXIT_CAMERA)
    if detector.warning:
        logger.log(EventType.DETECTOR_FALLBACK, detector.warning)

    session = processor.start()
    worker = processor.worker

    result = LoopResult(session, "closed by the user", EXIT_OK, quit_by_user=True)
    debug = False
    try:
        gui.namedWindow(window)
        while True:
            ok, frame = camera.read()
            if not ok:
                if camera.failed:
                    result = LoopResult(session, "webcam stopped delivering frames", EXIT_CAMERA)
                    logger.log(EventType.CAMERA_ERROR, result.reason, "FAILED",
                               phase=session.phase_name)
                    break
                time.sleep(0.03)
                if (gui.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue

            now = time.monotonic()
            analysis = processor.process(frame, now)
            if not analysis.valid:
                if (gui.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue

            debug_text = None
            if debug:
                debug_text = (f"detector={detector.backend} PAD={worker.liveness.state} "
                              f"worker_busy={worker.busy} {session.debug_text()}")
            alerts = list(session.alerts(now))
            message = banner(session) if banner else None
            if message:
                alerts.insert(0, message)
            shown = render(frame, analysis, session.status_lines(now, analysis),
                           session.challenge_prompt(now), debug_text, alerts)
            result.last_frame = shown
            done = finished(session, now)
            if done is not None:
                result = LoopResult(session, done[0], done[1], last_frame=shown)
                break
            gui.imshow(window, shown)
            key = gui.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("d"), ord("D")):
                debug = not debug
            if key in (ord("r"), ord("R")) and session.phase is Phase.BLOCKED:
                session.proctor_reset(now)
            try:  # window closed with the X button
                if gui.getWindowProperty(window, gui.WND_PROP_VISIBLE) < 1:
                    break
            except gui.error:
                break
    except KeyboardInterrupt:
        result = LoopResult(session, "keyboard interrupt", EXIT_OK, quit_by_user=True)
    finally:
        processor.stop(timeout=2)    # worker, module threads and models released
        camera.release()
    if result.quit_by_user:
        result.exit_code = quit_code(session)
    return result


def close_window(devices: Devices, window: str, final_image=None, seconds: float = 0.0) -> None:
    """Optionally show a last (already captured) image, then close all windows."""
    gui = devices.gui
    try:
        if final_image is not None and seconds > 0:
            gui.imshow(window, final_image)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if (gui.waitKey(50) & 0xFF) in (ord("q"), ord("Q")):
                    break
    finally:
        gui.destroyAllWindows()
        gui.waitKey(1)               # let OpenCV process the close on Windows
