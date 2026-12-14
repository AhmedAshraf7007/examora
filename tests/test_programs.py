"""
End-to-end tests of the two independent programs through their real entry points
(fake webcam / detector / models, no backend):

  Program 1 (examora/programs/pre_exam.py)
  Program 2 (examora/programs/exam_proctoring.py)
"""

import ast
import json
import subprocess
import sys
import unittest
from unittest import mock

from tests import program_fakes as fakes
from tests.helpers import PROJECT_ROOT, TempDirMixin
from tests.program_harness import press_when_logged

from examora.events import read_events
from examora.programs import exam_proctoring, pre_exam
from examora.programs.common import (EXIT_ALREADY_RUNNING, EXIT_NOT_VERIFIED, EXIT_OK,
                                     EXIT_TERMINATED, Devices, camera_lock)

FAST = {"challenge_directions": ("LEFT",), "initial_stable_seconds": 0.2,
        "pre_exam_retry_cooldown": 0.2}


def devices(gui, detector=None, **overrides):
    return Devices(camera=fakes.FakeCamera, detector=detector or fakes.make_detector(),
                   worker=fakes.ScriptedWorker, gui=gui,
                   settings_overrides=dict(FAST, **overrides))


def model_patches():
    return (mock.patch("examora.proctoring.phone_detection.PhoneDetector",
                       lambda s: fakes.FakeAnalyser(fakes.PHONE)),
            mock.patch("examora.proctoring.eye_tracking.GazeEstimator",
                       lambda s: fakes.FakeAnalyser(fakes.LOOKING)))


class ProgramTestBase(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        fakes.reset()
        self.log = self.tmp / "events.csv"

    def events(self):
        return [r["event_type"] for r in read_events(self.log)]

    def camera(self):
        self.assertEqual(len(fakes.FakeCamera.instances), 1, "exactly one webcam opened")
        return fakes.FakeCamera.instances[0]

    def run_program1(self, gui, *args):
        with mock.patch("builtins.print"):
            return pre_exam.main(["--log-file", str(self.log), "--success-display", "0", *args],
                                 devices(gui))


class Program1Tests(ProgramTestBase):
    def test_success_returns_true_releases_everything_and_stops(self):
        gui = fakes.FakeGui(time_limit=20)
        code = self.run_program1(gui)
        self.assertEqual(code, EXIT_OK)
        events = self.events()
        order = ["LIVENESS_PASS", "CHALLENGE_PASSED", "IDENTITY_MATCH", "EXAM_START_APPROVED"]
        self.assertEqual([events.index(e) for e in order],
                         sorted(events.index(e) for e in order), events)
        self.assertEqual(events[-1], "SESSION_ENDED")
        camera, worker = self.camera(), fakes.ScriptedWorker.instances[0]
        self.assertTrue(camera.released, "webcam released")
        self.assertTrue(worker.joined, "model thread stopped")
        self.assertTrue(gui.destroyed, "window closed")
        self.assertNotIn("q", gui.pressed, "it ended by itself, not by a key press")
        for monitoring in ("MONITORING_STARTED", "PHONE_DETECTED", "GAZE_CALIBRATED",
                           "MULTIPLE_FACES", "VERIFICATION_DELAYED"):
            self.assertNotIn(monitoring, events, "Program 1 never starts monitoring")
        self.assertEqual(sorted({j.kind for j in worker.jobs}), ["IDENTITY", "LIVENESS"])

    def test_verify_function_returns_a_local_true_result(self):
        result = pre_exam.verify(
            pre_exam.settings_from_args(pre_exam.parse_args(["--log-file", str(self.log)]),
                                        devices(None)),
            devices(fakes.FakeGui(time_limit=20)), success_display_seconds=0)
        self.assertTrue(result.verified)
        self.assertTrue(result.face_valid and result.is_live)
        self.assertEqual(result.identity, "MATCH")
        self.assertIn("no exam access", result.note)
        self.assertTrue(json.loads(result.to_json())["verified"])

    def test_spoof_is_not_verified(self):
        fakes.ScriptedWorker.pad_script = [fakes.SPOOF] * 3
        gui = fakes.FakeGui(press_when_logged(self.log, "REVIEW_REQUIRED", "q"), time_limit=20)
        result_file = self.tmp / "result.json"
        code = self.run_program1(gui, "--result-file", str(result_file))
        self.assertEqual(code, EXIT_NOT_VERIFIED)
        result = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertFalse(result["verified"])
        self.assertFalse(result["is_live"])
        self.assertEqual(self.events().count("EXAM_START_BLOCKED"), 3, "existing 3 attempts")
        self.assertNotIn("IDENTITY_MATCH", self.events())
        self.assertTrue(self.camera().released)

    def test_wrong_person_is_not_verified(self):
        fakes.ScriptedWorker.identity_script = [fakes.MISMATCH] * 3
        gui = fakes.FakeGui(press_when_logged(self.log, "REVIEW_REQUIRED", "q"), time_limit=30)
        result_file = self.tmp / "result.json"
        code = self.run_program1(gui, "--result-file", str(result_file))
        self.assertEqual(code, EXIT_NOT_VERIFIED)
        result = json.loads(result_file.read_text(encoding="utf-8"))
        self.assertFalse(result["verified"])
        self.assertFalse(result["face_valid"])
        self.assertTrue(result["is_live"], "the face was live, just not the registered student")
        self.assertEqual(result["identity"], "MISMATCH")

    def test_retry_after_failure_without_restarting(self):
        fakes.ScriptedWorker.pad_script = [fakes.SPOOF] * 3     # then LIVE / MATCH
        gui = fakes.FakeGui(press_when_logged(self.log, "REVIEW_REQUIRED", "r"), time_limit=30)
        gui_keys = gui.keys
        gui.keys = lambda g: None if "r" in g.pressed else gui_keys(g)   # press R once
        code = self.run_program1(gui)
        self.assertEqual(code, EXIT_OK)
        events = self.events()
        self.assertIn("PROCTOR_RESET", events)
        self.assertLess(events.index("PROCTOR_RESET"), events.index("EXAM_START_APPROVED"))
        self.assertEqual(len(fakes.FakeCamera.instances), 1, "same run, no restart")

    def test_quit_before_verification_is_not_verified(self):
        code = self.run_program1(fakes.FakeGui(lambda g: "q"))
        self.assertEqual(code, EXIT_NOT_VERIFIED)
        self.assertTrue(self.camera().released)

    def test_refuses_to_start_while_another_camera_program_runs(self):
        lock = camera_lock()
        self.assertTrue(lock.acquire())
        try:
            code = self.run_program1(fakes.FakeGui(time_limit=5))
        finally:
            lock.release()
        self.assertEqual(code, EXIT_ALREADY_RUNNING)
        self.assertEqual(fakes.FakeCamera.instances, [], "webcam not touched")


class Program1ProcessTests(TempDirMixin, unittest.TestCase):
    """Program 1 as a real, separate process."""

    def run_process(self, scenario):
        log = self.tmp / "events.csv"
        proc = subprocess.run([sys.executable, "-m", "tests.program_harness", scenario, str(log)],
                              cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=60)
        return proc, [r["event_type"] for r in read_events(log)]

    def test_process_exits_by_itself_after_success(self):
        proc, events = self.run_process("program1-success")
        self.assertEqual(proc.returncode, EXIT_OK, proc.stderr[-2000:])
        lines = proc.stdout.splitlines()
        self.assertIn("VERIFICATION SUCCESS: verified=True", proc.stdout)
        result = json.loads(next(l for l in lines if l.startswith("{")))
        self.assertTrue(result["verified"])
        self.assertIn("CAMERA released=True", lines)
        self.assertIn("NON_DAEMON_THREADS=[]", lines, "nothing keeps the process alive")
        self.assertNotIn("MONITORING_STARTED", events)

    def test_process_reports_failure(self):
        proc, events = self.run_process("program1-spoof")
        self.assertEqual(proc.returncode, EXIT_NOT_VERIFIED, proc.stderr[-2000:])
        self.assertIn("VERIFICATION FAILED: verified=False", proc.stdout)


class Program2Tests(ProgramTestBase):
    def run_program2(self, gui, *args, detector=None, **overrides):
        phone, gaze = model_patches()
        overrides.setdefault("evidence_dir", self.tmp / "image")    # never the real image/
        with phone, gaze, mock.patch("builtins.print"):
            return exam_proctoring.main(["--log-file", str(self.log), *args],
                                        devices(gui, detector, **overrides))

    def test_runs_independently_with_all_four_modules(self):
        """No Program 1 before it; random checks in TEST MODE (10 s interval)."""
        check_done = press_when_logged(self.log, "interval 1 (00:00-00:10) done", "q")
        calibrated = press_when_logged(self.log, "GAZE_CALIBRATED", "q")
        gui = fakes.FakeGui(lambda g: check_done(g) and calibrated(g), time_limit=25)
        code = self.run_program2(gui, "--test-mode", "--interval", "10")
        self.assertEqual(code, EXIT_OK)
        rows = read_events(self.log)
        events = [r["event_type"] for r in rows]
        self.assertNotIn("EXAM_START_APPROVED", events, "no pre-exam step in Program 2")
        self.assertIn("MONITORING_STARTED", events)
        started = [r for r in rows if r["event_type"] == "VERIFICATION_STARTED"]
        self.assertTrue(started and all(r["result"] == "PERIODIC" for r in started))
        self.assertIn("IDENTITY_MATCH", events)                   # A: face validation
        done = [r for r in rows if "interval 1 (00:00-00:10) done" in r["details"]]
        self.assertEqual(done[0]["result"], "PASSED")
        self.assertIn("PHONE_DETECTED", events)                   # C: phone detection
        self.assertIn("GAZE_CALIBRATED", events)                  # D: eye tracking
        self.assertIn("BEHAVIOUR_MODELS_READY", events)
        self.assertTrue(self.camera().released)
        self.assertTrue(gui.destroyed)
        self.assertTrue(fakes.FakeAnalyser.instances, "phone / gaze models were used")
        self.assertTrue(all(m.closed for m in fakes.FakeAnalyser.instances), "models released")
        self.assertIn("SESSION_ENDED", events)
        # evidence for the registered phone violation, saved under image/
        folders = list((self.tmp / "image").glob("exam_*/student_*"))
        self.assertEqual(len(folders), 1)
        records = json.loads((folders[0] / "violations.json").read_text(encoding="utf-8"))
        phone = [r for r in records["violations"] if r["violation_type"] == "phone_detection"]
        self.assertEqual(len(phone), 1, "one record for one continuous phone event")
        self.assertTrue((folders[0] / phone[0]["screenshot"]).is_file())
        self.assertTrue((folders[0] / phone[0]["video"]).is_file())
        self.assertEqual(phone[0]["video_status"], "saved")
        self.assertEqual(phone[0]["review_status"], "PENDING")

    def test_evidence_folder_uses_given_exam_and_student_ids(self):
        gui = fakes.FakeGui(press_when_logged(self.log, "PHONE_DETECTED", "q"), time_limit=20)
        self.run_program2(gui, "--exam-id", "123", "--student-id", "456")
        base = self.tmp / "image" / "exam_123" / "student_456"
        record = json.loads((base / "violations.json").read_text(encoding="utf-8"))["violations"][0]
        self.assertEqual((record["exam_id"], record["student_id"]), ("123", "456"))
        self.assertFalse(record["ids_temporary"])
        self.assertTrue((base / record["video"]).is_file(), "clip finished even though Q came first")

    def test_no_evidence_option(self):
        gui = fakes.FakeGui(press_when_logged(self.log, "PHONE_DETECTED", "q"), time_limit=20)
        self.run_program2(gui, "--no-evidence")
        self.assertIn("PHONE_DETECTED", self.events(), "detection itself still works")
        self.assertFalse((self.tmp / "image").exists())

    def test_ten_second_multiple_face_rule_terminates_the_exam(self):
        gui = fakes.FakeGui(time_limit=30)
        code = self.run_program2(gui, detector=fakes.make_detector(faces=2))
        self.assertEqual(code, EXIT_TERMINATED)
        rows = read_events(self.log)
        events = [r["event_type"] for r in rows]
        self.assertLess(events.index("MULTIPLE_FACES"), events.index("EXAM_TERMINATED"))
        terminated = rows[events.index("EXAM_TERMINATED")]
        self.assertIn("10 continuous seconds", terminated["details"])
        self.assertNotIn("q", gui.pressed, "terminated by the rule, not by a key")
        self.assertTrue(self.camera().released)
        folder = next((self.tmp / "image").glob("exam_*/student_*"))
        records = json.loads((folder / "violations.json").read_text(encoding="utf-8"))["violations"]
        records = [r for r in records if r["violation_type"] != "phone_detection"]  # fake phone
        self.assertEqual([r["violation_type"] for r in records], ["multiple_faces", "exam_terminated"])
        for record in records:
            self.assertTrue((folder / record["screenshot"]).is_file())
            self.assertEqual(record["video_status"], "saved")
        self.assertIn("truncated", records[1]["video_note"], "exam ended right after it")

    def test_production_interval_is_unchanged_without_test_mode(self):
        args = exam_proctoring.parse_args([])
        self.assertFalse(args.test_mode)
        from examora.config import DEFAULT_SETTINGS
        self.assertEqual(DEFAULT_SETTINGS.identity_check_interval, 300)
        self.assertEqual(exam_proctoring.test_mode_overrides(60)["identity_check_interval"], 60)


class IndependenceTests(unittest.TestCase):
    def imports(self, name):
        tree = ast.parse((PROJECT_ROOT / "examora" / "programs" / name).read_text(encoding="utf-8"))
        return [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]

    def test_neither_program_imports_or_launches_the_other(self):
        self.assertFalse([m for m in self.imports("pre_exam.py") if "exam_proctoring" in m])
        self.assertFalse([m for m in self.imports("exam_proctoring.py") if "pre_exam" in m])
        for name in ("pre_exam.py", "exam_proctoring.py"):
            source = (PROJECT_ROOT / "examora" / "programs" / name).read_text(encoding="utf-8")
            self.assertNotIn("subprocess", source)
            self.assertNotIn("Popen", source)

    def test_program1_records_no_evidence(self):
        self.assertFalse([m for m in self.imports("pre_exam.py") if "evidence" in m])
        self.assertTrue([m for m in self.imports("exam_proctoring.py") if "evidence" in m])


if __name__ == "__main__":
    unittest.main()
