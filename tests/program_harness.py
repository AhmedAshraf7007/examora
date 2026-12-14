"""
Runs Program 1 or Program 2 in a SEPARATE PROCESS with the fakes of
program_fakes.py, so tests can check that the process really ends.

    python -m tests.program_harness program1-success <log.csv>
    python -m tests.program_harness program1-spoof   <log.csv>
    python -m tests.program_harness program2         <log.csv>

After the program returns it prints the threads still alive (none expected
besides the main thread) and exits with the program's exit code.
"""

import sys
import threading
from pathlib import Path
from unittest import mock

from tests import program_fakes as fakes

from examora.programs.common import Devices


def press_when_logged(log, text: str, key: str):
    """A FakeGui key function: press `key` once `text` appears in the event log."""
    def keys(gui):
        path = Path(log)
        return key if path.exists() and text in path.read_text(encoding="utf-8") else None
    return keys


def main() -> int:
    scenario, log = sys.argv[1], sys.argv[2]
    fakes.reset()
    devices = Devices(camera=fakes.FakeCamera, detector=fakes.make_detector(),
                      worker=fakes.ScriptedWorker, gui=fakes.FakeGui(time_limit=20),
                      settings_overrides={"challenge_directions": ("LEFT",),
                                          "initial_stable_seconds": 0.2,
                                          "pre_exam_retry_cooldown": 0.2})
    if scenario.startswith("program1"):
        from examora.programs import pre_exam
        if scenario == "program1-spoof":
            fakes.ScriptedWorker.pad_script = [fakes.SPOOF] * 3
            devices.gui = fakes.FakeGui(press_when_logged(log, "REVIEW_REQUIRED", "q"),
                                        time_limit=20)
        code = pre_exam.main(["--log-file", log, "--success-display", "0"], devices)
    else:
        from examora.programs import exam_proctoring
        devices.gui = fakes.FakeGui(time_limit=3)            # runs 3 s, then Q
        devices.settings_overrides["evidence_dir"] = Path(log).parent / "image"
        with mock.patch("examora.proctoring.phone_detection.PhoneDetector",
                        lambda s: fakes.FakeAnalyser(fakes.PHONE)), \
                mock.patch("examora.proctoring.eye_tracking.GazeEstimator",
                           lambda s: fakes.FakeAnalyser(fakes.LOOKING)):
            code = exam_proctoring.main(["--log-file", log], devices)
    camera = fakes.FakeCamera.instances[0]
    print(f"CAMERA released={camera.released}", flush=True)
    alive = [t.name for t in threading.enumerate()
             if t is not threading.main_thread() and t.is_alive() and not t.daemon]
    print(f"NON_DAEMON_THREADS={alive}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
