"""
End-to-end tests of the FastAPI integration (examora/api): the real app, the real
WebSocket protocol, the real ExamSession / modules / evidence recorder, with the
fake detector, model worker and phone / eye-tracking models of program_fakes.py
(no webcam, no model files). Frames are real JPEG bytes, as the browser sends them.
"""

import base64
import json
import time
import unittest
from unittest import mock

import cv2

from tests import program_fakes as fakes
from tests.helpers import TempDirMixin

try:
    from fastapi.testclient import TestClient
    from examora.api.config import ServerConfig
    from examora.api.server import create_app
    HAVE_FASTAPI = True
except ImportError:  # pragma: no cover - fastapi not installed
    HAVE_FASTAPI = False

from examora.programs.common import Devices

KEY = {"X-API-Key": "test-key"}
FAST = {"challenge_directions": ("LEFT",), "initial_stable_seconds": 0.2,
        "pre_exam_retry_cooldown": 0.2}


def jpeg(image=fakes.FRAME) -> bytes:
    ok, data = cv2.imencode(".jpg", image)
    assert ok
    return data.tobytes()


REFERENCE = base64.b64encode(jpeg()).decode()


@unittest.skipUnless(HAVE_FASTAPI, "fastapi is not installed")
class ApiTestCase(TempDirMixin, unittest.TestCase):
    detector = None
    overrides = {}

    def setUp(self):
        super().setUp()
        fakes.reset()
        self.patches = [mock.patch("examora.proctoring.phone_detection.PhoneDetector",
                                   lambda s: fakes.FakeAnalyser(fakes.PHONE)),
                        mock.patch("examora.proctoring.eye_tracking.GazeEstimator",
                                   lambda s: fakes.FakeAnalyser(fakes.LOOKING))]
        for patch in self.patches:
            patch.start()
        self.config = ServerConfig(api_key="test-key", data_dir=self.tmp / "data",
                                   preload_models=False, share_phone_model=False,
                                   allowed_origins=("https://examora.example",),
                                   allow_test_mode=True,
                                   settings_overrides=dict(FAST, **self.overrides))
        devices = Devices(detector=self.detector or fakes.make_detector(),
                          worker=fakes.ScriptedWorker)
        self.client = TestClient(create_app(self.config, devices))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        for patch in self.patches:
            patch.stop()
        super().tearDown()

    # ------------------------------------------------------------ helpers
    def create(self, path, session_id, **body):
        body = dict({"student_id": "ST1", "exam_id": "EX1", "session_id": session_id,
                     "reference_image": REFERENCE}, **body)
        return self.client.post(path, json=body, headers=KEY)

    def connect(self, created):
        ws = self.client.websocket_connect(created["websocket_path"])
        socket = ws.__enter__()
        socket.send_text(json.dumps({"type": "auth", "token": created["client_token"]}))
        ready = socket.receive_json()
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(ready["session_id"], created["session_id"])
        return ws, socket

    def stream_until(self, socket, stop, seconds=15.0):
        """Send frames stop-and-wait (as the browser client does) until stop(reply)."""
        deadline = time.monotonic() + seconds
        replies = []
        while time.monotonic() < deadline:
            socket.send_bytes(jpeg())
            reply = socket.receive_json()
            replies.append(reply)
            if stop(reply) or reply["type"] == "final":
                return replies
            time.sleep(0.01)
        self.fail(f"condition not reached; last reply: {replies[-1] if replies else None}")

    def pass_pre_exam(self, session_id="PRE1"):
        created = self.create("/pre-exam", session_id).json()
        ws, socket = self.connect(created)
        try:
            replies = self.stream_until(socket, lambda r: False)
        finally:
            ws.__exit__(None, None, None)
        return created, replies


class HealthAndAuthTests(ApiTestCase):
    def test_health_is_public_but_details_need_the_key(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertNotIn("model_errors", body)
        self.assertIn("model_errors", self.client.get("/health", headers=KEY).json())

    def test_backend_endpoints_need_the_api_key(self):
        body = {"student_id": "S", "exam_id": "E", "session_id": "X", "reference_image": REFERENCE}
        self.assertEqual(self.client.post("/pre-exam", json=body).status_code, 401)
        self.assertEqual(self.client.post("/pre-exam", json=body,
                                          headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(self.client.post("/stop-monitoring",
                                          json={"session_id": "X"}).status_code, 401)

    def test_ids_are_validated_and_unique(self):
        self.assertEqual(self.create("/pre-exam", "../etc").status_code, 422)
        self.assertEqual(self.create("/pre-exam", "A1").status_code, 200)
        self.assertEqual(self.create("/pre-exam", "A1").json()["error"], "session_exists")

    def test_reference_photo_is_required_and_checked(self):
        self.assertEqual(self.create("/pre-exam", "R1", reference_image=None).json()["error"],
                         "reference_image_required")
        bad = base64.b64encode(b"not an image").decode()
        self.assertEqual(self.create("/pre-exam", "R2", reference_image=bad).json()["error"],
                         "invalid_frame")

    def test_wrong_token_and_wrong_program_are_refused(self):
        created = self.create("/pre-exam", "T1").json()
        with self.client.websocket_connect(created["websocket_path"]) as socket:
            socket.send_text(json.dumps({"type": "auth", "token": "guess"}))
            self.assertEqual(socket.receive_json()["code"], "unauthorized")
        with self.client.websocket_connect("/ws/exam-monitoring/T1") as socket:
            socket.send_text(json.dumps({"type": "auth", "token": created["client_token"]}))
            self.assertEqual(socket.receive_json()["code"], "unauthorized")

    def test_foreign_website_origin_is_refused(self):
        created = self.create("/pre-exam", "O1").json()
        with self.assertRaises(Exception):
            with self.client.websocket_connect(created["websocket_path"],
                                               headers={"origin": "https://evil.example"}) as s:
                s.receive_json()

    def test_demo_page_only_in_dev_mode(self):
        self.assertEqual(self.client.get("/demo/examora-client.js").status_code, 404)
        dev = TestClient(create_app(ServerConfig(api_key="k", dev_mode=True,
                                                 data_dir=self.tmp / "dev",
                                                 preload_models=False),
                                    Devices(detector=fakes.make_detector(),
                                            worker=fakes.ScriptedWorker)))
        self.assertEqual(dev.get("/demo/examora-client.js").status_code, 200)

    def test_abandoned_session_is_stopped_after_the_grace_period(self):
        self.config.reconnect_grace_seconds = 0.0
        created = self.create("/pre-exam", "G1").json()
        ws, _ = self.connect(created)
        ws.__exit__(None, None, None)                      # the browser goes away
        manager = self.client.app.state.manager
        for _ in range(50):
            if not manager.get("G1").connected:
                break
            time.sleep(0.02)
        time.sleep(0.05)               # Windows monotonic clock ticks every ~15 ms
        manager.reap()
        status = self.client.get("/sessions/G1", headers=KEY).json()
        self.assertEqual(status["state"], "finished")
        self.assertFalse(status["final"]["access_granted"])

    def test_capacity_limit(self):
        self.config.max_sessions = 1
        self.assertEqual(self.create("/pre-exam", "C1").status_code, 200)
        self.assertEqual(self.create("/pre-exam", "C2").json()["error"], "server_full")


class PreExamTests(ApiTestCase):
    def test_verification_passes_then_the_session_stops(self):
        created, replies = self.pass_pre_exam("PRE1")
        final = replies[-1]
        self.assertEqual(final["type"], "final")
        self.assertEqual(final["status"], "success")
        self.assertTrue(final["face_verified"] and final["liveness_passed"]
                        and final["access_granted"])
        self.assertEqual(final["result"]["exit_code"], 0)
        # the head-turn challenge was shown to the student on the way
        self.assertTrue(any(r.get("challenge") for r in replies if r["type"] == "result"))
        # Program 1 stopped immediately: model worker joined, session finished
        self.assertTrue(fakes.ScriptedWorker.instances[0].joined)
        status = self.client.get("/pre-exam/PRE1", headers=KEY).json()
        self.assertEqual(status["state"], "finished")
        self.assertTrue(status["final"]["access_granted"])

    def test_three_spoof_attempts_block_until_proctor_reset(self):
        fakes.ScriptedWorker.pad_script = [fakes.SPOOF] * 3
        created = self.create("/pre-exam", "PRE2").json()
        ws, socket = self.connect(created)
        try:
            replies = self.stream_until(socket, lambda r: r.get("status") == "blocked")
            self.assertFalse(replies[-1]["access_granted"])
            self.assertTrue(self.client.post("/pre-exam/PRE2/proctor-reset",
                                             headers=KEY).json()["reset"])
            replies = self.stream_until(socket, lambda r: False)   # LIVE now: passes
            self.assertTrue(replies[-1]["access_granted"])
        finally:
            ws.__exit__(None, None, None)

    def test_invalid_frame_is_reported_and_the_session_continues(self):
        created = self.create("/pre-exam", "PRE3").json()
        ws, socket = self.connect(created)
        try:
            socket.send_bytes(b"garbage")
            self.assertEqual(socket.receive_json()["code"], "invalid_frame")
            socket.send_bytes(jpeg())
            self.assertEqual(socket.receive_json()["type"], "result")
        finally:
            ws.__exit__(None, None, None)

    def test_base64_text_frames_are_accepted(self):
        created = self.create("/pre-exam", "PRE4").json()
        ws, socket = self.connect(created)
        try:
            socket.send_text(json.dumps({"type": "frame", "image":
                                         "data:image/jpeg;base64," + REFERENCE}))
            self.assertEqual(socket.receive_json()["type"], "result")
            socket.send_text(json.dumps({"type": "ping"}))
            self.assertEqual(socket.receive_json()["type"], "pong")
        finally:
            ws.__exit__(None, None, None)


class MonitoringTests(ApiTestCase):
    overrides = {"multiple_face_grace_seconds": 0.3, "multiple_face_terminate_seconds": 1.0,
                 "evidence_post_seconds": 0.5, "evidence_pre_seconds": 0.5}

    def start_monitoring(self, session_id="MON1", **body):
        pre, _ = self.pass_pre_exam("PRE-" + session_id)
        response = self.create("/exam-monitoring", session_id,
                               pre_exam_session_id=pre["session_id"], **body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_monitoring_needs_a_passed_pre_exam(self):
        self.assertEqual(self.create("/exam-monitoring", "M0").json()["error"],
                         "pre_exam_required")
        fakes.ScriptedWorker.pad_script = [fakes.SPOOF] * 3
        created = self.create("/pre-exam", "PREX").json()
        self.client.post("/stop-monitoring", json={"session_id": "PREX"}, headers=KEY)
        self.assertEqual(self.create("/exam-monitoring", "M1",
                                     pre_exam_session_id="PREX").json()["error"],
                         "pre_exam_not_passed")
        self.assertEqual(created["program"], "pre_exam")

    def test_phone_violation_is_pushed_with_evidence_and_stop_returns_the_summary(self):
        created = self.start_monitoring("MON1")
        ws, socket = self.connect(created)
        try:
            replies = self.stream_until(socket, lambda r: r.get("violation_detected"))
        finally:
            ws.__exit__(None, None, None)
        reply = replies[-1]
        self.assertEqual(reply["violation_type"], "phone_detection")
        self.assertTrue(reply["phone_detected"])
        event = reply["new_violations"][0]
        self.assertEqual((event["student_id"], event["exam_id"], event["session_id"]),
                         ("ST1", "EX1", "MON1"))
        self.assertNotIn(str(self.tmp), json.dumps(reply))          # no local paths
        self.assertTrue(event["evidence"]["screenshot_url"].endswith("/V001/screenshot"))

        final = self.client.post("/stop-monitoring", json={"session_id": "MON1",
                                                           "reason": "exam finished"},
                                 headers=KEY).json()
        self.assertEqual(final["status"], "stopped")
        self.assertFalse(final["terminated"])
        self.assertGreaterEqual(final["summary"]["warnings_total"], 1)
        self.assertEqual(final["violations"][0]["evidence_status"]["video_status"], "saved")
        shot = self.client.get(event["evidence"]["screenshot_url"], headers=KEY)
        self.assertEqual((shot.status_code, shot.headers["content-type"]), (200, "image/jpeg"))
        video = self.client.get(event["evidence"]["video_url"], headers=KEY)
        self.assertEqual(video.status_code, 200)
        self.assertEqual(self.client.get(event["evidence"]["screenshot_url"]).status_code, 401)
        # all model threads were released
        self.assertTrue(all(a.closed for a in fakes.FakeAnalyser.instances))

    def test_eye_tracking_and_modules_report_their_state(self):
        created = self.start_monitoring("MON2", options={"phone_detection": False})
        ws, socket = self.connect(created)
        try:
            replies = self.stream_until(socket, lambda r: r.get("eye_status") == "normal")
        finally:
            ws.__exit__(None, None, None)
        self.assertEqual(replies[-1]["modules"]["phone_detection"], "disabled")
        self.assertEqual(replies[-1]["modules"]["eye_tracking"], "active")


class TerminationTests(ApiTestCase):
    detector = fakes.make_detector(faces=2)
    overrides = {"multiple_face_grace_seconds": 0.3, "multiple_face_terminate_seconds": 1.0,
                 "evidence_post_seconds": 0.5, "evidence_pre_seconds": 0.5,
                 "phone_detection_enabled": False, "gaze_tracking_enabled": False}

    def test_multiple_faces_terminate_the_exam(self):
        self.config.require_pre_exam = False
        created = self.create("/exam-monitoring", "MON3").json()
        ws, socket = self.connect(created)
        try:
            replies = self.stream_until(socket, lambda r: False)
        finally:
            ws.__exit__(None, None, None)
        final = replies[-1]
        self.assertEqual(final["type"], "final")
        self.assertTrue(final["terminated"])
        self.assertIn("more than one face", final["termination_reason"])
        types = [v["violation_type"] for v in final["violations"]]
        self.assertEqual(types, ["multiple_faces", "exam_terminated"])
        # a second connection only gets the final result
        ws, socket = self.connect(created)
        try:
            self.assertEqual(socket.receive_json()["type"], "final")
        finally:
            ws.__exit__(None, None, None)


class IsolationTests(ApiTestCase):
    def test_two_students_never_share_results(self):
        self.config.require_pre_exam = False
        a = self.create("/exam-monitoring", "SA", student_id="STA").json()
        b = self.create("/exam-monitoring", "SB", student_id="STB",
                        options={"phone_detection": False}).json()
        wa, sa = self.connect(a)
        wb, sb = self.connect(b)
        try:
            self.stream_until(sa, lambda r: r.get("violation_detected"))
            for _ in range(20):
                sb.send_bytes(jpeg())
                self.assertFalse(sb.receive_json().get("violation_detected"))
        finally:
            wa.__exit__(None, None, None)
            wb.__exit__(None, None, None)
        va = self.client.get("/sessions/SA/violations", headers=KEY).json()["violations"]
        vb = self.client.get("/sessions/SB/violations", headers=KEY).json()["violations"]
        self.assertTrue(va and all(v["student_id"] == "STA" for v in va))
        self.assertEqual(vb, [])

    def test_a_second_browser_cannot_join_a_session(self):
        created = self.create("/pre-exam", "D1").json()
        ws, _ = self.connect(created)
        try:
            with self.client.websocket_connect(created["websocket_path"]) as other:
                other.send_text(json.dumps({"type": "auth", "token": created["client_token"]}))
                self.assertEqual(other.receive_json()["code"], "already_connected")
        finally:
            ws.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
