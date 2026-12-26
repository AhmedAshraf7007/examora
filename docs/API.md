# Examora AI Service: FastAPI integration

This document is for the **frontend team** (the exam pages), the **backend team** (the main Examora backend), and whoever deploys the AI service.

The AI itself (models, thresholds, rules) is unchanged. This service only changes **where the camera frames come from**. The website's camera sends them over a WebSocket, and the existing Python AI processes them.

---

## 1. Architecture

```
 Student's browser (Examora website)                Main Examora backend
 ───────────────────────────────────                ────────────────────
 getUserMedia() ─► <video> ─► canvas ─► JPEG         authenticates students, owns exams,
        │                                            database, instructor dashboard
        │  WebSocket (wss://), JPEG frames                 │  ▲
        ▼  + JSON results back                             │  │ webhook: warning events
 ┌──────────────────────────────────────────────┐          │  │ (HMAC-signed)
 │ Examora AI service (FastAPI, this repository) │◄─────────┘  │
 │   /ws/pre-exam/{id}     ─► PreExamProcessor ──┼─ Program 1 (existing AI)
 │   /ws/exam-monitoring/{id} ─► ExamMonitoring- ┼─ Program 2 (existing AI)
 │                             Processor         │──────────────┘
 │   HTTP (X-API-Key): create / stop sessions,   │  evidence download (screenshots, clips)
 │   results, violations, evidence               │
 └──────────────────────────────────────────────┘
```

* The AI service **never opens a webcam** (no `cv2.VideoCapture`). Every frame comes from the browser.
* Each student session (student ID + exam ID + session ID) gets its own processor, event log, registered photo and evidence folder, so results from two students can never mix.
* The command-line programs (`python pre_exam_verification.py`, `python exam_proctoring.py`) still work exactly as before with a local webcam.

### What changed in the Python project

| File | Change |
|---|---|
| `examora/programs/common.py` | The per-frame AI step was moved out of the webcam loop into **`FrameProcessor`** (face detection → `FrameStore.publish` → evidence hook → `ExamSession.update`). The webcam loop now calls it and behaves as before. Also added `session_view()` (the preview's status lines, challenge instruction and banners as data) and `SetupError` / `require_settings()`. |
| `examora/programs/pre_exam.py` | Added **`PreExamProcessor.process_pre_exam_frame(frame)`**: Program 1 fed with external frames. On success it stops the model worker and releases every model immediately. `verify()` and `main()` are unchanged. |
| `examora/programs/exam_proctoring.py` | Added **`ExamMonitoringProcessor.process_exam_frame(frame)`** and `stop()`: Program 2 fed with external frames, with the same `ExamSession(stage="proctoring")`, the same `EvidenceRecorder` and the same event log. `run()` and `main()` are unchanged; they now share the session factory. |
| `examora/evidence.py` | `EvidenceEventLogger` gained an optional `listener(row, record)` so that new violations can be pushed. Nothing else changed. |
| `examora/api/` (new) | `server.py` (FastAPI app), `sessions.py` (session manager), `models.py` (shared model loading), `webhook.py`, `schemas.py`, `config.py`. |
| `web/examora-client.js` (new) | Browser client (camera → canvas → WebSocket). |
| `web/demo.html` (new) | Test page, served only in development mode. |
| `run_api.py`, `requirements-api.txt`, `tests/test_api.py` (new) | Launcher, dependencies, tests. |

### What did not change

All models and weights (ArcFace, Fasnet/MiniFASNet, YuNet, YOLO11, MediaPipe Face Landmarker) and every threshold in `examora/config.py` are untouched. So are all the rules:
* pre-exam: passive anti-spoofing, then the mandatory random head-turn challenge, then anti-spoofing on fresh frames, then ArcFace, with 3 attempts and a proctor reset
* during the exam:
  * one random identity check in every 5-minute interval, at an undisclosed moment, with a confirmation run
  * multiple faces: an incident after 3 s, **exam terminated after 10 continuous seconds**
  * no face: an incident after 5 s
  * phone detection with multi-frame confirmation and a cooldown
  * eye tracking with a per-student baseline
* evidence: a screenshot and a 5 s + 7 s clip per violation, plus `violations.json`

### Shared models (loaded once per server)

| Model | How it is shared |
|---|---|
| ArcFace and Fasnet (DeepFace) | Built once at start-up (DeepFace caches them per process). Calls are serialised with one lock for thread safety. Each session still embeds **its own** registered photo. |
| YOLO11 phone detector | **One** onnxruntime session for all students. Each student still has their own `PhoneTracker`. |
| MediaPipe Face Landmarker | **One per session.** It runs in VIDEO mode and keeps tracking state per stream, so it cannot be shared. |
| YuNet face detector | One per session (it's light). |

---

## 2. Install and run

```powershell
cd student_identification
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-api.txt
```

**Development** (API key `dev-key`, any origin, test intervals allowed, test page at `/demo/demo.html`):

```powershell
$env:EXAMORA_DEV_MODE = "1"
$env:EXAMORA_DEV_REFERENCE = "image\test2.jpeg"   # optional: registered photo when none is uploaded
.venv\Scripts\python.exe run_api.py               # http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000/demo/demo.html` in Chrome, allow the camera, then click **1. Start pre-exam verification**. Interactive API docs (Swagger) are at `http://127.0.0.1:8000/docs`.

**Production-like:**

```powershell
$env:EXAMORA_API_KEY = "<long random secret, shared with the main backend only>"
$env:EXAMORA_ALLOWED_ORIGINS = "https://examora.example.com"
$env:EXAMORA_WEBHOOK_URL = "https://backend.examora.example.com/ai/events"
$env:EXAMORA_WEBHOOK_SECRET = "<another long random secret>"
$env:EXAMORA_DATA_DIR = "D:\examora-ai-data"        # private folder, never served statically
.venv\Scripts\python.exe run_api.py --host 0.0.0.0 --port 8000 --ssl-certfile cert.pem --ssl-keyfile key.pem
```

All settings are listed in `examora/api/config.py`. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `EXAMORA_API_KEY` | (required) | Backend-to-AI secret. **Never sent to the browser.** |
| `EXAMORA_ALLOWED_ORIGINS` | empty | Website origins allowed to open the WebSocket. |
| `EXAMORA_MAX_SESSIONS` | 4 | Students processed at the same time by this process (see §9). |
| `EXAMORA_REQUIRE_PRE_EXAM` | 1 | Monitoring needs a passed pre-exam session for the same student and exam. |
| `EXAMORA_WEBHOOK_URL` / `_SECRET` | empty | Where warning events are pushed, and the HMAC key. |
| `EXAMORA_RECONNECT_GRACE` | 60 | Seconds a session waits for the browser to reconnect before it is stopped. |
| `EXAMORA_TOKEN_TTL` | 900 | Seconds the client token may be used for the **first** connection. |
| `EXAMORA_RESULT_TTL` | 3600 | Seconds a finished session's result and evidence links stay available. |
| `EXAMORA_ALLOW_TEST_MODE` | 0 (1 in dev) | Allows `test_mode_interval` (for example 60 s instead of 300 s). |

Always run **one worker process** (`workers=1`). Sessions live in that process's memory. To serve more students, run more instances (§9).

---

## 3. Security model

| Who | Credential | Can do |
|---|---|---|
| Main backend | `X-API-Key` header (`EXAMORA_API_KEY`) | Create and stop sessions, read results, violations and evidence |
| Student's browser | `client_token`: random, one session, expires if unused | Stream frames for **that one session**, and receive its results |

* The browser never sees the API key. It gets only `websocket_path` and `client_token` from the main backend, after the backend has authenticated the student.
* The token is sent as the **first WebSocket message**, not in the URL, because URLs end up in logs. Comparisons are constant-time.
* Only one browser connection per session at a time (a second one is refused with close code 4409).
* The WebSocket `Origin` must be in `EXAMORA_ALLOWED_ORIGINS` (outside dev mode), which protects against cross-site WebSocket hijacking. CORS uses the same list.
* Use **HTTPS/WSS in production**, either with `--ssl-certfile/--ssl-keyfile` or behind a TLS reverse proxy (nginx, IIS, a cloud load balancer). Browsers allow `getUserMedia` only on HTTPS or `localhost`.
* No local file paths are ever returned. Evidence is downloaded through authenticated endpoints, and webhook payloads contain no images or paths.
* Registered photos are stored per session in `EXAMORA_DATA_DIR/sessions/<id>/reference.jpg` and deleted when the session's result expires.
* Session, student and exam IDs must match `^[A-Za-z0-9._-]{1,64}$`, so no path tricks are possible.

**Important:** `access_granted: true` from the AI is a *recommendation*. The **main backend** decides whether the student may start the exam. It must read the result itself, through the webhook or `GET /pre-exam/{id}`, and never trust a value the browser reports.

---

## 4. HTTP API (backend → AI service)

Every endpoint except `GET /health` needs the header `X-API-Key: <EXAMORA_API_KEY>`. Errors look like this:

```json
{"status": "error", "error": "session_exists", "message": "session_id 'S1' is already in use"}
```

### `GET /health`

```json
{"status": "ok", "service": "examora-ai", "models_ready": true,
 "models": {"arcface": "READY", "fasnet": "READY", "phone_yolo11": "READY",
            "face_landmarker": "PER_SESSION", "yunet": "PER_SESSION"},
 "active_sessions": 0, "max_sessions": 4,
 "camera": "frames come from the website (no server webcam)"}
```

With a valid API key, the response also includes `model_errors`, `warm_up_seconds` and the webhook counters.

### `POST /pre-exam`: create a pre-exam verification session (Program 1)

```json
{
  "student_id": "20231234",
  "exam_id": "CS401-final",
  "session_id": "pre-7f3a9c",
  "reference_image": "<base64 JPEG/PNG of the student's registered photo>"
}
```

Response `200`:

```json
{
  "session_id": "pre-7f3a9c", "student_id": "20231234", "exam_id": "CS401-final",
  "program": "pre_exam",
  "websocket_path": "/ws/pre-exam/pre-7f3a9c",
  "client_token": "q8Yw...43 chars...",
  "token_expires_in": 900,
  "recommended_fps": 10, "frame_width": 640, "frame_height": 480
}
```

Errors:
* `401`: wrong or missing API key
* `409 session_exists`
* `422 reference_image_required`, `422 invalid_frame` (the photo can't be decoded), `422 setup_error`
* `503 server_full`

### `GET /pre-exam/{session_id}` and `GET /sessions/{session_id}`

These return the session's state: `state` (`active` or `finished`), `connected`, `frames_processed`, `frames_dropped`, `warnings_total`, `last` (the latest per-frame result) and `final` (the final result, once it has finished).

### `POST /pre-exam/{session_id}/proctor-reset`

This is the existing proctor retry: after 3 failed attempts the session is `blocked`, and this endpoint allows new attempts. Response: `{"session_id": "...", "reset": true}`.

### `POST /exam-monitoring`: create a during-exam monitoring session (Program 2)

```json
{
  "student_id": "20231234",
  "exam_id": "CS401-final",
  "session_id": "mon-7f3a9c",
  "pre_exam_session_id": "pre-7f3a9c",
  "reference_image": "<base64>",
  "options": {"phone_detection": true, "eye_tracking": true, "evidence": true}
}
```

* `pre_exam_session_id` is required while `EXAMORA_REQUIRE_PRE_EXAM=1`. That pre-exam session must have passed for the **same** student and exam (otherwise `403 pre_exam_required` or `403 pre_exam_not_passed`).
* `reference_image` is optional here. If it is left out, the photo of the passed pre-exam session is reused.
* `options.test_mode_interval` (testing only, needs `EXAMORA_ALLOW_TEST_MODE=1`) sets the random identity check interval, for example 60 s instead of 300 s.

The response has the same shape as `/pre-exam`, with `program: "exam_monitoring"` and `websocket_path: "/ws/exam-monitoring/mon-7f3a9c"`.

### `POST /stop-monitoring`: stop a session safely

```json
{"session_id": "mon-7f3a9c", "reason": "exam submitted"}
```

This stops the model threads, writes every evidence clip (cut short if needed), closes the browser's WebSocket with a final message, and returns the final result:

```json
{
  "type": "final", "program": "exam_monitoring", "status": "stopped", "done": true,
  "terminated": false, "termination_reason": null,
  "session_id": "mon-7f3a9c", "student_id": "20231234", "exam_id": "CS401-final",
  "summary": {"exit_code": 0, "stopped": "exam submitted", "terminated": false,
              "identity_checks": 9, "incidents": {"PHONE_DETECTED": 1},
              "warnings_total": 1, "evidence_records": 1, "evidence_videos_saved": 1,
              "identity_check_interval": 300.0, "...": "..."},
  "violations": [ { "...": "see §6" } ]
}
```

It also works for a pre-exam session: it cancels the verification, and the result is not verified. Calling it again returns the same final result.

### `GET /sessions/{session_id}/violations`

Returns every warning of the session with its evidence status (`video_status`: `recording`, `saved` or `failed`).

### `GET /sessions/{session_id}/evidence/{violation_id}/screenshot|video`

Downloads the JPEG or the MP4 (H.264 on Windows, otherwise MPEG-4) so that the backend can store it permanently. The video returns `409 video_not_ready` until the clip has been written. That happens about 7 s after the violation, or when the session stops.

---

## 5. WebSocket protocol (browser ↔ AI service)

URL: `wss://<ai-host><websocket_path>`, for example `wss://ai.examora.example/ws/exam-monitoring/mon-7f3a9c`.

| Direction | Message |
|---|---|
| browser → server | **First:** `{"type": "auth", "token": "<client_token>"}` (within 10 s) |
| server → browser | `{"type": "ready", "session_id": ..., "recommended_fps": 10, "frame_width": 640, "frame_height": 480}` |
| browser → server | **Frames:** binary messages, each one JPEG image (recommended). Alternative: `{"type": "frame", "image": "<base64 or data: URL>"}` |
| server → browser | `{"type": "result", ...}` for each processed frame (§6) |
| server → browser | `{"type": "final", ...}` once, then the server closes the socket (code 1000) |
| server → browser | `{"type": "error", "code": "invalid_frame" \| "frame_too_large" \| "bad_message" \| "processing_error", "message": ...}`. The session continues. |
| browser ↔ server | `{"type": "ping"}` → `{"type": "pong"}` (optional keep-alive) |

Close codes: `4401` bad or expired token, `4403` origin not allowed, `4409` another connection is already open for this session, `1000` finished.

**Flow control:** the server processes only the **newest** frame. Frames that arrive while it is busy are dropped and counted (`frames_dropped`), never queued. The client in `web/examora-client.js` sends the next frame only after the previous result has arrived, and no faster than `fps`.

**Frames:** 640×480 JPEG at about 0.8 quality (25–40 KB) and 10 fps is about 3 Mbit/s for each student. Larger frames are downscaled on the server to 640×480, the resolution the thresholds were tuned for. **Send the frame unmirrored.** Mirror only the on-screen preview (CSS `transform: scaleX(-1)`), otherwise the head-turn direction is reversed.

**Reconnecting:** if the connection drops, the browser may reconnect with the **same** token while the session is active. A monitoring session is stopped (and the backend is notified) if the browser doesn't come back within `EXAMORA_RECONNECT_GRACE` (60 s). Any gap in frames longer than 3 s is written to the session's event log (`CAMERA_ERROR`, result `STREAM_GAP`) for the proctor.

---

## 6. Results

### Pre-exam: per-frame result

```json
{
  "type": "result", "program": "pre_exam",
  "status": "in_progress",
  "phase": "PRE_EXAM",
  "face_count": 1, "face_detected": true,
  "image_issue": null, "image_issue_message": null,
  "status_message": "LIVENESS CHALLENGE - FOLLOW THE INSTRUCTION",
  "status_level": "INFO",
  "verification_message": "CHECK IN PROGRESS: CHALLENGE",
  "challenge": {"instruction": "SLOWLY TURN YOUR HEAD LEFT  (8s)", "direction": "LEFT"},
  "alerts": [],
  "attempt": 0, "max_attempts": 3, "check_in_progress": true,
  "face_verified": null, "liveness_passed": null, "access_granted": false,
  "done": false, "processing_ms": 20.0, "frames_dropped": 0
}
```

* `status` is one of `loading`, `in_progress`, `challenge`, `blocked`, `success`, `failed` or `setup_error`.
* `status_level` is one of `OK`, `INFO`, `WARN`, `ALERT` or `MUTED`.
* `challenge` is non-null only while the head-turn challenge is running.

**Show `status_message` and `challenge.instruction` to the student.** They are the same texts the desktop program shows, and the head-turn challenge can only be passed if the student sees the instruction. `image_issue` is one of `TOO_DARK`, `TOO_BRIGHT`, `BLURRY`, `FACE_TOO_SMALL` or `FACE_AT_EDGE`.

### Pre-exam: final result (verification passed, then the program stops at once)

```json
{
  "type": "final", "program": "pre_exam", "status": "success",
  "face_verified": true, "liveness_passed": true, "access_granted": true, "done": true,
  "session_id": "pre-7f3a9c", "student_id": "20231234", "exam_id": "CS401-final",
  "result": {"verified": true, "face_valid": true, "is_live": true,
             "reason": "identity and liveness verified", "attempts": 1,
             "liveness": "LIVE+CHALLENGE", "identity": "MATCH", "identity_distance": 0.31,
             "exit_code": 0, "session_id": "pre-7f3a9c"}
}
```

After 3 failed attempts the per-frame results show `status: "blocked"`. The session waits for `POST /pre-exam/{id}/proctor-reset` or `POST /stop-monitoring`.

### Exam monitoring: per-frame result

This example is real output from the service with the real models:

```json
{
  "type": "result", "program": "exam_monitoring", "status": "monitoring", "phase": "MONITORING",
  "face_count": 1, "face_detected": true, "multiple_faces": false,
  "multiple_faces_seconds": 0.0, "no_face_seconds": 0.0,
  "phone_detected": false,
  "eye_status": "normal",
  "identity_check_in_progress": false,
  "modules": {"phone_detection": "active", "eye_tracking": "active"},
  "open_incidents": [],
  "status_message": "EXAM IN PROGRESS - MONITORING ACTIVE", "status_level": "OK",
  "verification_message": "IDENTITY NOT VERIFIED YET",
  "challenge": null, "alerts": [],
  "violation_detected": false, "violation_type": null, "new_violations": [],
  "warnings_total": 0,
  "terminated": false, "termination_reason": null, "done": false,
  "processing_ms": 19.7, "frames_dropped": 0
}
```

* `eye_status` is one of `normal`, `left`, `right`, `down`, `up`, `away`, `closed`, `no_face`, `looking_<dir>` (an incident is open), `calibrating`, `paused`, `loading`, `unavailable` or `disabled`.
* `challenge.instruction` goes through three steps: `LOOK STRAIGHT AT THE CAMERA`, then `SLOWLY TURN YOUR HEAD LEFT|RIGHT`, then `NOW LOOK BACK AT THE CAMERA`, each followed by the seconds left. `direction` is set only during the turn step.
* Each `modules` entry is `active`, `paused`, `loading`, `unavailable` or `disabled`. A model that fails to load disables only its own module.
* `open_incidents` is a list of `face_missing`, `multiple_faces`, `phone_detection` and `eye_tracking`.

During a random identity check, `identity_check_in_progress` is `true`. If the anti-spoofing result is uncertain, `challenge` asks for a head turn, exactly as in the desktop program. The moment of the next check is **never** sent.

### A new warning (inside `new_violations`, and pushed to the backend)

```json
{
  "violation_id": "V001",
  "violation_type": "phone_detection",
  "event_type": "PHONE_DETECTED",
  "timestamp": "2026-12-26T16:40:12",
  "student_id": "20231234", "exam_id": "CS401-final", "session_id": "mon-7f3a9c",
  "details": "Mobile Phone Detected: confirmed in 3/5 detections ...; confidence 0.82; ...",
  "score": 0.82,
  "warning_number": 1,
  "has_screenshot": true, "has_video": true,
  "evidence": {"screenshot_url": "/sessions/mon-7f3a9c/evidence/V001/screenshot",
               "video_url": "/sessions/mon-7f3a9c/evidence/V001/video"}
}
```

`violation_type` comes from the existing evidence system:

| Type | Event |
|---|---|
| `phone_detection` | `PHONE_DETECTED` |
| `multiple_faces` | `MULTIPLE_FACES` (3 s) |
| `exam_terminated` | `EXAM_TERMINATED` (10 s) |
| `eye_tracking` | `GAZE_AWAY` |
| `face_mismatch` | Random check: identity mismatch confirmed |
| `face_validation_failed` | Random check: spoof or failed challenge, or no check possible |
| `face_missing` | `FACE_MISSING` (5 s) |

The same continuing violation (for example a phone held for 20 s) is **one** warning, as in the existing system.

### Exam terminated (multiple faces for 10 continuous seconds)

The browser receives `{"type": "final", "status": "terminated", "terminated": true, "termination_reason": "exam terminated: more than one face visible for 10 continuous seconds (max faces seen: 2)", ...}`. The evidence is written, the session is stopped, and the backend receives `exam.terminated` and `session.stopped` webhooks.

---

## 7. Webhook (AI service → main backend)

If `EXAMORA_WEBHOOK_URL` is set, the service sends `POST` requests with this body:

```json
{"event": "violation", "delivery_id": "3f2c...", "sent_at": "2026-12-26T14:40:12+00:00",
 "data": { "...": "the warning object above" }}
```

| `event` | When | `data` |
|---|---|---|
| `violation` | Each new warning | The warning object (§6) |
| `pre_exam.completed` | Pre-exam ends (passed, failed, cancelled) | The pre-exam final result |
| `pre_exam.proctor_reset` | After a proctor reset | Session IDs |
| `exam.terminated` | The 10-second multiple-face rule ended the exam | The monitoring final result |
| `session.stopped` | A monitoring session ended (any reason) | The monitoring final result |
| `session.connection_lost` | The browser didn't reconnect within the grace period | Session IDs |

Headers: `X-Examora-Event`, `X-Examora-Delivery` (use it to ignore duplicates), and `X-Examora-Signature: sha256=<hex HMAC-SHA256 of the raw body with EXAMORA_WEBHOOK_SECRET>`. Answer with any `2xx`. Failed deliveries are retried twice (after 1 s and 3 s). The backend can always re-read everything with `GET /sessions/{id}/violations`.

Verifying the signature (Python; the same idea works in Node, PHP or C#):

```python
import hashlib, hmac
def valid(raw_body: bytes, header: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header or "")
```

---

## 8. Integration guide

### Frontend team (exam pages)

No frontend code was supplied, so `web/examora-client.js` is plain JavaScript that works with any framework (React, Vue, Angular or none). Load it with `<script src="examora-client.js">` or `require` / `import` it.

1. **Get the session from your backend.** The page asks the main backend (with the student's normal login) for `{aiServerUrl, websocket_path, client_token}`. The backend creates the AI session; the browser never calls the AI's HTTP API.
2. **Request the camera and show it:**
   ```js
   const client = new ExamoraCameraClient({
     aiServerUrl: "wss://ai.examora.example",
     websocketPath: session.websocket_path,
     clientToken: session.client_token,
     video: document.getElementById("camera"),   // <video autoplay muted playsinline>
     onResult: showResult, onFinal: onFinished, onError: showProblem, onStatus: showConnection,
   });
   await client.startCamera();     // navigator.mediaDevices.getUserMedia (HTTPS or localhost only)
   ```
   Mirror the preview only with CSS: `video { transform: scaleX(-1); }`.
3. **Capture frames with a canvas, and 4. send them over the WebSocket:** `client.connect()` does both (640×480 JPEG, one frame in flight, about 10 fps).
5. **Show the AI results:**
   ```js
   function showResult(r) {
     banner.textContent = r.status_message;            // colour by r.status_level
     instruction.textContent = r.challenge ? r.challenge.instruction : "";   // head-turn challenge
     warnings.innerHTML = r.alerts.map((a) => `<p>${a}</p>`).join("");
     if (r.violation_detected) toast(`Warning #${r.warnings_total}: ${r.violation_type}`);
   }
   ```
6. **Successful pre-exam verification:** `onFinal(f)` receives `f.access_granted === true`. The AI has already stopped Program 1. Tell your backend, which checks the result itself, and wait for it to return the monitoring session.
7. **Start monitoring:** create a new `ExamoraCameraClient` with the monitoring `websocket_path` and `client_token` from the backend. You can reuse the same `<video>`.
8. **Stop at the end of the exam:** the backend calls `POST /stop-monitoring`. The browser then receives `onFinal` and should call `client.stop()` to release the camera. If `onFinal` reports `terminated: true`, show the termination screen.

Things to handle:
* Camera permission denied: `startCamera()` throws `NotAllowedError`.
* `onError({code: "connection_refused"})`: the token is wrong or expired, or the session is already open somewhere else.
* `onStatus("reconnecting")`: show "reconnecting…". The client retries automatically.
* Browsers slow down timers in **background tabs**, which reduces the frame rate. Keep the exam page in the foreground (for example with a fullscreen exam mode).

A complete working page is in `web/demo.html`. It also plays the backend's role, for testing only.

### Backend team (main Examora backend)

| Responsibility | Main backend | AI service |
|---|---|---|
| Authenticate students and staff | ✅ | ❌ |
| Create exam sessions, choose session IDs, give the browser its `websocket_path` and `client_token` | ✅ (`POST /pre-exam`, `POST /exam-monitoring`) | Issues the token |
| Registered photo of each student | ✅ Stores it, sends it at session creation | Uses it for this session only, then deletes it |
| Decide that the exam may start | ✅ (reads `pre_exam.completed` or `GET /pre-exam/{id}`) | Recommends (`access_granted`) |
| Run the AI on frames, generate warnings and evidence | ❌ | ✅ |
| Permanent database records of warnings | ✅ (from the `violation` webhook) | Keeps them only until `EXAMORA_RESULT_TTL` |
| Permanent storage of screenshots and videos | ✅ (downloads them through the evidence endpoints) | Temporary local copy |
| Exam status (in progress, terminated, submitted) | ✅ | Reports `exam.terminated` |
| **Warning limit** (for example "close the exam after N warnings") | ✅ Counts `violation` events (`warning_number`), then calls `POST /stop-monitoring` and closes the exam | ❌ No such rule exists in the AI (see §11) |
| End the AI session when the exam is submitted or times out | ✅ `POST /stop-monitoring` | Finalises the evidence |
| Instructor dashboard (violations, evidence, review status) | ✅ | ❌ |

Typical sequence:

```
1. student opens the exam   → backend: POST /pre-exam {student_id, exam_id, session_id, reference_image}
                            → gives {websocket_path, client_token} to that student's page
2. page streams frames      → AI: per-frame results to the page
3. AI webhook pre_exam.completed (access_granted=true) → backend marks "verified", unlocks the exam
4. backend: POST /exam-monitoring {..., pre_exam_session_id} → gives the new token to the page
5. during the exam: webhook "violation" → store the warning; GET .../evidence/V001/screenshot and
   .../video (when video_status = "saved") → store the files; check the warning limit
6. exam submitted / time up / limit reached → POST /stop-monitoring → store the summary
   (or webhook exam.terminated → mark the exam terminated)
```

The AI service keeps evidence under `EXAMORA_DATA_DIR/evidence/exam_<id>/student_<id>/`. Delete it from there once the backend has copied it.

---

## 9. Performance, concurrency and deployment

Measured on the development laptop (AMD Ryzen 7 5800H, 16 logical cores, CPU only, all models active, 640×480 JPEG, 10 fps target):

| Students at once | Frames/s each | Round trip p50 / p95 | Server CPU | Memory |
|---|---|---|---|---|
| 1 | 9.5 | 24 / 30 ms | 15% | 650 MB |
| 4 | 6.8 | 146 / 195 ms | 68% | 825 MB |

What this means:
* **One server process handles about 4 students** with good responsiveness on this kind of machine. That is why `EXAMORA_MAX_SESSIONS` defaults to 4, and a fifth session gets `503 server_full`. The rules are time-based (3 s, 5 s, 10 s), so about 7 fps still works, but don't go much lower: the head-turn challenge needs several consecutive frames.
* Per student, the cost is YuNet on every frame, MediaPipe about 10 times a second, YOLO11 4 times a second, and short ArcFace/MiniFASNet checks at random moments. The Python per-frame logic runs under the GIL, so one process doesn't scale across all cores.
* **To serve a whole class:** run several instances (one process each, on one or more machines) behind a load balancer. Send each session to the same instance every time (sticky routing): for example, the backend records which instance created a session and gives the browser that instance's `wss://` URL. A GPU (onnxruntime-gpu/DirectML, `phone_execution_provider` in `config.py`) cuts the YOLO11 cost.
* Each session creates a few threads (model worker, phone, eye tracking, evidence writer) and frees all of them when the session ends.
* Measure on your real server before an exam: open N test sessions with the demo page or a script, and watch `processing_ms`, `frames_dropped` and CPU.

---

## 10. Testing procedure

### Automated (no webcam, no models needed)

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Result at handover: **224 tests, all passing**. These are the original 205 tests (the desktop programs still behave exactly as before) plus 19 new tests in `tests/test_api.py`. The new tests drive the real FastAPI app over a real WebSocket, sending real JPEG frames, through the real ExamSession, modules and evidence recorder, with the project's fake detector and models. They cover:
* the API key and client token, foreign origins, ID validation, duplicates and capacity
* the reference photo
* pre-exam success, after which Program 1 stops
* 3 spoof attempts leading to blocked, then the proctor reset
* invalid frames and base64 frames
* monitoring needing a passed pre-exam
* a phone warning with its screenshot and video download, and the stop summary
* eye-tracking and module states
* multiple faces terminating the exam
* two students' sessions staying separate
* a second browser being refused
* an abandoned session being stopped
* the demo page being served only in dev mode

### Manual, with your real webcam

1. `$env:EXAMORA_DEV_MODE="1"; .venv\Scripts\python.exe run_api.py`. In the console, wait for `/health` to show `models_ready: true` (about 2 s).
2. In Chrome, open `http://127.0.0.1:8000/demo/demo.html` and choose your registered photo.
3. **1. Start pre-exam verification.** Allow the camera. Follow the head-turn instruction, then expect `ACCESS GRANTED - pre-exam program stopped`.
4. Try it with a photo or a phone screen held to the camera: anti-spoofing should fail, and after 3 attempts the session is `blocked`.
5. **2. Start exam monitoring.** The test interval is 60 s, so a random identity check should run within the first minute.
6. Hold a phone in view: a `phone_detection` warning appears with its screenshot.
7. Look away for more than 4 s: an `eye_tracking` warning.
8. Leave the camera for more than 5 s: a `face_missing` warning.
9. Let a second person into the picture: `multiple_faces` after 3 s, then **exam terminated** after 10 s.
10. **3. Stop monitoring.** Check the summary, and check that the clips exist (`server_data/evidence/...`, or download them through the API).

### What was verified here, and what was not

| Item | Status |
|---|---|
| FastAPI starts and loads all real models (ArcFace, Fasnet, YOLO11; MediaPipe per session) | ✅ Verified with the real models (`/health`, warm-up 1.5 s) |
| Frames from a WebSocket client reach the Python AI | ✅ Verified (a Python client, and the real `examora-client.js` run in Node with a stubbed camera and canvas) |
| Real anti-spoofing on incoming frames | ✅ A still photo was rated SPOOF: pre-exam blocked after 3 attempts |
| Real ArcFace on decoded frames | ✅ MATCH (distance 0.011) against the registered photo; a blank frame gives ERROR, not mismatch |
| Random validation in its interval, confirmation run, warning with evidence | ✅ Verified with the real models (20 s test interval) |
| No-face warning with a real screenshot and H.264 clip, downloaded through the API | ✅ Verified |
| Pre-exam stops immediately after success; stop and cleanup | ✅ Tests (fake models) |
| Multiple-face termination, phone warning, eye-tracking state through the API | ✅ Tests (fake models). The detection models themselves are unchanged and covered by the existing tests. |
| **A live person passing the full pre-exam (head turn) in a real browser** | ⚠️ **Not tested here.** There is no webcam in this environment. Use the manual procedure above. |
| Real phone, gaze and multiple-person detection on live browser frames | ⚠️ Not tested live. Same procedure. |
| Production TLS, reverse proxy, several instances | ⚠️ Not tested; deployment-specific |

---

## 11. Known gaps (decide before production)

* **Warning limit:** the existing AI has **no** "close the exam after N warnings" rule. The only automatic termination is multiple faces for 10 s. The integration reports a running `warning_number` and `warnings_total`, and the **backend** enforces the limit (§8). If you want the limit inside the AI service instead, it is a small addition, but it would be a new rule.
* **"The student leaves and another person returns":** the existing AI handles this with the no-face incident (5 s), the random identity checks, and face-continuity checks during a verification run. It does **not** start an identity check immediately when a face reappears. Adding that would change the detection logic, so it was not done without your decision.
* Sessions are in memory. A server restart ends running sessions (the backend sees no more webhooks; `GET` returns 404). Evidence already written stays on disk.
* `access_granted` is advisory. The backend must make the decision (§3).
