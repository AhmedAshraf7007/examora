# Examora – Student Face Verification

Webcam-based student identification for online exams:

1. **Pre-exam gate**: the exam can start only after one verification run passes. A run checks for exactly one clear face, then passive anti-spoofing, then a **mandatory** random head-turn challenge, then anti-spoofing again on new frames, then an ArcFace identity match.
2. **During the exam**: lightweight face detection runs on every frame, and an identity check runs **once in every 5-minute interval, at a random moment the student can't predict or see**. Missing or extra faces are logged as incidents for a proctor to review.
3. **Behaviour monitoring during the exam** (see [Behaviour monitoring](#behaviour-monitoring-phone-detection-and-eye-tracking)): **mobile phone detection** (YOLO) and **eye tracking** (MediaPipe Face Mesh) run on their own threads, using the same webcam frames, and log incidents the same way.

These run as **two independent programs**: Program 1 (pre-exam verification) and Program 2 (proctoring during the exam). See [The two programs](#the-two-programs).

The system doesn't accuse a student by itself; it records evidence for a human to review. The one exception is a single automatic rule: **more than one face visible for 10 continuous seconds terminates the exam** (`EXAM_TERMINATED`).

---

## How a verification run works

### First validation (before the exam): every step is mandatory, in this order

```
1. exactly one clear face for 1 s (fast YuNet detector, every frame)
        ▼
2. passive PAD on 5 new frames (DeepFace Fasnet / MiniFASNet, ONNX)
        │ LIVE (every frame ≥ 0.95)     → continue
        │ SPOOF                         → FAILED, attempt rejected
        │ UNCERTAIN / UNAVAILABLE       → INCONCLUSIVE, attempt not successful
        ▼
3. random head-turn challenge: ALWAYS, in addition to PAD
   "SLOWLY TURN YOUR HEAD LEFT/RIGHT", checked with YuNet landmarks
        │ passed            │ failed twice → FAILED
        ▼
4. passive PAD again on frames captured AFTER the movement, same rules as step 2
        ▼
5. ArcFace identity check on a frame captured AFTER the movement
   (up to 3 attempts, a new frame each time)
        │ MATCH → PASSED → exam starts
        │ 2 genuine mismatches → FAILED     │ error → INCONCLUSIVE
```

**Decision rule:** PAD LIVE (step 2) **and** challenge passed **and** PAD LIVE (step 4) **and** ArcFace match. A passed challenge never overrides a SPOOF, UNCERTAIN or UNAVAILABLE PAD result, and ArcFace runs last and is never counted as liveness evidence.

**Face continuity:** from the start of the run to the last check, the run is aborted if the face disappears for more than 0.5 s, or jumps more than 0.6 face widths between two frames. This stops someone doing the head turn themselves and then holding up a photo for the later checks.

A face that doesn't move can never pass step 3: the challenge needs the measured head yaw to go from frontal, past the threshold in the requested direction, and back to frontal. A fixed delay doesn't count, and neither does a face that is merely present.

### Random re-verification during the exam (`schedule.py`)

The exam is divided into consecutive 5-minute intervals (00:00–05:00, 05:00–10:00, …), counted from the moment monitoring starts. In **each** interval, exactly **one** verification runs at a random moment:

```
exam start        05:00               10:00               15:00
|---- interval 1 ---|---- interval 2 ---|---- interval 3 ---|
      ^ 01:23                   ^ 09:55      ^ 12:10           (example times)
```

- **Unpredictable.**
  - Each interval's moment is drawn independently, with the operating system's random generator (`random.SystemRandom`).
  - It is never shown: the old "Next check in Ns" countdown is gone.
  - It is never logged in advance. The log records it only *after* that interval's check finished (`VERIFICATION_COMPLETED … at random time 01:23`).
- **Reliable exam clock.** The intervals are anchored to `time.monotonic()` at the start of monitoring. Changing the Windows clock, retrying, or a failed check can't move them.
- **No resetting.**
  - Within a session, no key or action restarts the schedule, and retries never re-draw a later time.
  - Restarting the application doesn't skip anything either: it starts a new, logged session that has to pass the full pre-exam verification (PAD + head turn + ArcFace) again.
- **One job at a time.** A check never starts while another model job is running, and checks never overlap.
- **Interval boundaries.** The moment is at least `verification_min_gap_seconds` (15 s) after the previous check, and at least `verification_end_margin_seconds` (10 s) before the interval ends, so the check normally finishes inside its interval. If retries run past the end of an interval, the next interval's moment is re-drawn at random from what's left of that interval. If a whole interval passes (for example, the camera stalled for minutes), it's logged as `VERIFICATION_MISSED`, never silently skipped.

Each check is the existing flow: passive PAD, then ArcFace on fresh frames (up to 3, a match on any of them passes), with **no challenge** when PAD says LIVE. If PAD is UNCERTAIN, a conditional head-turn challenge runs, then PAD on new frames, which must now be LIVE.

| Situation | What happens |
|---|---|
| **Correct student** | PASSED. Nothing else happens until the next interval's random moment. |
| **No face / unclear image** at the moment | Wait up to 10 s for a clear single face, then log `VERIFICATION_DELAYED` and retry after 15 s. After 4 attempts in total: `VERIFICATION_MISSED` (incident). The exam is never ended by this. |
| **Different person** | Inside one run, a mismatch needs 2 of 3 fresh frames (as before). The run is then **confirmed by a second run 10 s later**. Only if that one fails too is `REVIEW_REQUIRED` (incident) logged. If the confirmation run matches, the interval passes. |
| SPOOF | Handled like a mismatch: confirmed by a second run, then `REVIEW_REQUIRED`. |
| Second face / face swap during a check | The run is aborted as INCONCLUSIVE and retried in the same interval. |

As before, a confirmed failure is flagged once per series: consecutive failed intervals don't repeat `REVIEW_REQUIRED`. There is no warning counter or automatic termination in this project. "Warning" here means the `INCIDENT` rows a proctor reviews, which is what the existing code did.

| Result | Meaning |
|---|---|
| **PASSED** | Face count OK, required liveness evidence present, identity matched. |
| **FAILED** | Positive evidence of a problem: confirmed mismatch, failed challenge, or a spoof verdict after a passed challenge. Flagged for review. |
| **INCONCLUSIVE** | Something could not be checked: model or frames unavailable, unconfirmed mismatch. **Never treated as a mismatch or as misconduct.** |

Rules worth knowing:

- **Identity matching is not liveness.** A photo of the student matches too, so liveness is checked separately and is always required before the exam starts.
- **No faked liveness, no bypass.** If the PAD model can't be loaded, the exam **cannot start**, and there is no option to accept the challenge alone. If the YuNet landmarks are missing, the mandatory challenge can't run, so the exam can't start either.
- **Honest liveness labels.** `LIVE+CHALLENGE` means PAD returned LIVE before and after the head turn. `LIVE+CHALLENGE(initial UNCERTAIN)` is possible only for scheduled checks during the exam.
- **Frozen-frame check.** If the frames used for PAD are almost identical (a still image fed in as the camera, or a frozen camera), a LIVE verdict is downgraded to UNCERTAIN and a challenge is required. This was added because in testing, Fasnet alone rated a still photo LIVE (0.996).
- **No challenge on routine checks.** The challenge is mandatory only for the first validation. A scheduled check during the exam asks for a head turn only when passive PAD is uncertain or suspicious.
- **Fresh frames everywhere.** Retries and post-challenge checks only use frames captured after the previous step, never a reused frame.
- **One job at a time.** A single background thread runs every model call, so checks never overlap and the preview never freezes.

---

## Project structure

```
student_identification/
├── pre_exam_verification.py PROGRAM 1: python pre_exam_verification.py
├── exam_proctoring.py       PROGRAM 2: python exam_proctoring.py [--test-mode]
├── main.py                  previous combined mode (both stages in one process)
├── requirements.txt
├── examora/
│   │   # --- exam workflow and stages ---------------------------------------------
│   ├── app.py               main loop: one camera, face detection, preview
│   ├── monitor.py           ExamSession: STARTING -> Module A -> proctoring controller
│   │                        (stage "pre_exam" = Program 1, "proctoring" = Program 2)
│   ├── programs/
│   │   ├── pre_exam.py           Program 1 (exits after verification)
│   │   ├── exam_proctoring.py    Program 2 (runs until Q or termination)
│   │   └── common.py             shared camera loop, settings, exit codes
│   ├── single_instance.py   one camera program at a time (OS file lock)
│   ├── pre_exam_verification.py   Module A: identity verification before the exam
│   ├── verification_runner.py     shared engine of one verification run (used by A and B)
│   ├── proctoring/          during-exam modules and their controller
│   │   ├── controller.py         lifecycle, frame distribution, results, cleanup
│   │   ├── periodic_validation.py  Module B: random check in every 5-minute interval
│   │   ├── multiple_faces.py       Module C: multiple faces / no face incidents
│   │   ├── phone_detection.py      Module D: runs phone.py on its own thread, logs incidents
│   │   ├── eye_tracking.py         Module E: runs gaze.py on its own thread, logs incidents
│   │   └── frames.py               shared latest-frame slot + analyser threads
│   │   # --- algorithms and models (used by the modules above) -------------------
│   ├── detection.py         fast face detection (YuNet, Haar fallback), quality, yaw
│   ├── liveness.py          passive PAD (Fasnet) + head-turn challenge
│   ├── identity.py          ArcFace verification via DeepFace
│   ├── flow.py              decision logic for one verification run (pure, tested)
│   ├── schedule.py          one random identity check per 5-minute interval
│   ├── phone.py             mobile phone detection (YOLO11n ONNX) + multi-frame confirmation
│   ├── gaze.py              eye tracking (MediaPipe Face Landmarker) + duration logic
│   ├── worker.py            the single background model thread (PAD / ArcFace)
│   │   # --- infrastructure and tools -------------------------------------------
│   ├── config.py            ALL settings and paths (edit here)
│   ├── camera.py            webcam capture + thread-safe FrameStore
│   ├── events.py            CSV event log + legacy log migration
│   ├── conditions.py        grace-period helper + status levels (shared)
│   ├── preview.py           mirrored preview window / overlay
│   ├── behaviourtest.py     live stand-alone test of phone detection / eye tracking
│   ├── fetch_models.py      downloads / exports the two behaviour models into models/
│   ├── selfcheck.py         environment check without a webcam
│   ├── calibrate.py         live view of yaw / PAD scores for tuning
│   ├── padprobe.py          record raw PAD outputs (live vs phone vs print) to CSV
│   └── migrate_log.py       convert the old exam_violations.csv
├── tests/                   unit tests (+ optional model/webcam tests)
├── image/                   test1.jpeg, test2.jpeg (registered photo = test2.jpeg)
├── models/                  yolo11n_480x640.onnx (phone, default), yolo11s_480x640.onnx
│                            (phone, more accurate), face_landmarker.task (eye tracking)
├── logs/                    examora_events.csv (new log), legacy_events_migrated.csv
└── backups/                 exam_violations_backup_2026-10-24.csv (byte-identical copy)
```

### How the modules work together

```
camera (one, app.py) ──frame──> FaceDetector (YuNet, every frame) ──analysis──┐
                     └─frame──────────────────────────────────────────────────┤
                                                                              ▼
ExamSession (monitor.py)   STARTING ──> PRE_EXAM: Module A ──pass──> MONITORING: ProctoringController
                                             │                                 ├─ B periodic validation ─┐
                                             └── VerificationRunner <──────────┘   (shared run engine,   │
                                                 (PAD + challenge + ArcFace jobs     one check at a time) │
                                                  on the single worker thread)                           │
                                                                               ├─ C multiple faces        │
                                                                               ├─ D phone  (own thread) ◄─ LatestFrame
                                                                               └─ E gaze   (own thread) ◄─┘
every module ──> EventLogger (logs/examora_events.csv): INCIDENT rows for violations
```

- **Module A** (pre-exam) depends only on the shared `VerificationRunner`. It reports *passed* (the exam starts and the controller takes over) or *blocked* (proctor review needed), and doesn't know about the during-exam modules.
- **The controller** starts the phone/gaze model threads at application start so they load during the pre-exam stage. It starts B and C when the exam starts, and hands each camera frame to D and E through one `LatestFrame` slot, which is copied only while they're active. It pauses E during a head-turn challenge. At the end it closes open incidents (with their durations), stops the threads and releases the models.
- **Failures stay contained:** a module whose model can't load is disabled alone (`MODEL_INIT_FAILED`), and a model that crashes on a frame is skipped while the other modules continue.
- **All modules report through the same `EventLogger`:** one `INCIDENT` row per confirmed violation, never an automatic exam termination.

The older scripts (`claude_webcam.py`, `exam_version.py`, `webcam_recognition.py`, `test_face.py`) and `exam_violations.csv` are left **untouched**. The `examora` package replaces them. Delete them yourself once you no longer need them.

---

## Setup (PowerShell)

The existing `.venv` already has everything installed. To use it:

```powershell
cd "C:\Users\Ahmed Ashraf\student_identification"
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow it for this window only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Or skip activation and call the interpreter directly: `.\.venv\Scripts\python.exe main.py`.

To build a new environment elsewhere:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps mediapipe==1.2.3     # eye tracking; --no-deps keeps opencv-python intact
python -m examora.fetch_models             # behaviour models, see below
```

DeepFace runs on its **ONNX backend** here, so TensorFlow is not needed. Don't install TensorFlow unless you deliberately want to switch backends.

### Check the environment (no webcam needed)

```powershell
python -m examora.selfcheck
```

This loads ArcFace, compares the registered photo with itself and with `image/test1.jpeg`, and loads the PAD and YuNet models. On first use, DeepFace downloads missing weights into `%USERPROFILE%\.deepface\weights`: ArcFace (≈137 MB), Fasnet (2 × 1.7 MB) and YuNet (0.2 MB).

---

## The two programs

Two separate programs, each started on its own, each opening and releasing its own webcam. Neither one starts the other, and neither needs a backend or website.

### Program 1: pre-exam face verification + anti-spoofing

```powershell
python pre_exam_verification.py
```

It runs the existing pre-exam verification (Module A): one clear face → passive anti-spoofing → random head-turn challenge → anti-spoofing again → ArcFace match, with up to 3 attempts.

- **Success:** the green line `VERIFICATION SUCCESS - IDENTITY AND LIVENESS CONFIRMED` shows for 1.5 s (`--success-display` changes that). Then the webcam, model thread and window are released and **the process exits** with code **0**, printing:
  ```
  VERIFICATION SUCCESS: verified=True (identity MATCH, liveness LIVE+CHALLENGE)
  {"verified": true, "face_valid": true, "is_live": true, ..., "exit_code": 0, "note": "local result only - no exam access is granted by this program"}
  ```
- **Failure:** a red `VERIFICATION FAILED (attempt n/3) - retrying` banner appears and it tries again automatically. After 3 failed attempts it shows `VERIFICATION FAILED - R: try again   Q: quit`.
  - **R** retries in the same run (the existing proctor reset).
  - **Q** exits with code **1** and prints `VERIFICATION FAILED: verified=False (...)` and the JSON line, which includes `face_valid` / `is_live` so you can see what failed.
- **The result is local only**: the exit code, the JSON line (`--result-file` also writes it to a file), or `examora.programs.pre_exam.verify()` from Python, which returns a `VerificationResult` with `.verified`. It grants no exam access.
- It never starts face monitoring, multiple-face detection, phone detection, eye tracking or periodic checks.

### Program 2: proctoring during the exam

```powershell
python exam_proctoring.py                          # production timing: one random check per 5 minutes
python exam_proctoring.py --test-mode              # TEST MODE: one random check per 60 s
python exam_proctoring.py --test-mode --interval 30
```

It starts monitoring as soon as the models are loaded (no pre-exam step) and runs until **Q**:
- **random identity validation** once in every interval (ArcFace + anti-spoofing, confirmation run on a mismatch);
- **multiple faces**: incident after 3 s, **exam terminated after 10 continuous seconds** (exit code 6);
- the no-face incident;
- **phone detection** (YOLO11);
- **eye tracking** (MediaPipe).

Every violation goes to `logs/examora_events.csv` with this run's `proctor-…` session id. On exit it prints a summary (checks done, incidents by type) and releases the webcam, model threads and window.

Test mode changes the interval only for that run; `config.py` keeps 300 s.

### Notes

- **Exit codes:** 0 OK / verified · 1 not verified · 3 webcam problem · 5 another Examora camera program is already running · 6 exam terminated · 7 setup problem (models, registered photo, configuration).
- **Only one camera program at a time:** an operating-system lock (`logs/.examora_camera.lock`) stops Program 1 and Program 2 from using the webcam simultaneously. It's released automatically when a program ends, even after a crash.
- **Standalone (command-line) mode:** Program 2 doesn't check that Program 1 succeeded, and both use the local registered photo `image/test2.jpeg`. Through the website integration below, Program 2 starts only after a passed Program 1 for the same student and exam, and the backend sends each student's own photo.

### Website integration (FastAPI)

The website's camera can feed both programs, with no webcam opened by Python. `python run_api.py` starts a FastAPI service. The browser sends JPEG frames over a WebSocket, and the same AI (`PreExamProcessor.process_pre_exam_frame` / `ExamMonitoringProcessor.process_exam_frame`, built on the same `ExamSession`) returns JSON results. Warnings and evidence go to the main backend. The protocol, frontend and backend integration, security, deployment and testing are described in **[docs/API.md](docs/API.md)**. A browser client is in `web/examora-client.js`.

## Violation evidence (Program 2)

For every violation that Program 2's existing violation system **registers** (an `INCIDENT` row in the event log), it saves a **JPG screenshot** and an **MP4 video**. Nothing is saved for ordinary detection frames, and the exam is never recorded as a whole.

```
image/                                  (the registered photos test1/test2.jpeg stay where they are)
  exam_<exam id>/
    student_<student id>/
      screenshots/phone_detection_002_20261212-164629.jpg
      videos/phone_detection_002_20261212-164629.mp4
      violations.json
```

```powershell
python exam_proctoring.py --exam-id 123 --student-id 456     # -> image/exam_123/student_456/
python exam_proctoring.py                                    # -> image/exam_local-proctor-<time>/student_local-proctor-<time>/
python exam_proctoring.py --no-evidence                      # detection only, no files
```

Without IDs, a temporary local session ID is used and the record says `"ids_temporary": true`.

| Logged violation | Evidence type |
|---|---|
| `PHONE_DETECTED` | `phone_detection` |
| `MULTIPLE_FACES` (3 s) | `multiple_faces` |
| `EXAM_TERMINATED` (multiple faces for 10 s) | `exam_terminated` |
| `GAZE_AWAY` | `eye_tracking` |
| `REVIEW_REQUIRED` with identity MISMATCH (random 5-minute check, confirmed) | `face_mismatch` |
| `REVIEW_REQUIRED` for another reason (spoof, failed challenge) / `VERIFICATION_MISSED` | `face_validation_failed` |
| `FACE_MISSING` | `face_missing` |

- **Screenshot:** the current camera frame at full resolution, JPEG quality 95. The face boxes, the phone box with its confidence, and the violation ID, type and time are drawn on a **copy**; the frame the AI uses is never changed.
- **Video:** a rolling buffer keeps the last **5 s** of the same camera frames (15 per second). A violation saves those 5 s plus the next **7 s** as H.264 MP4 (MPEG-4 if H.264 is unavailable). It uses no second camera.
- **One set of files per violation:**
  - The same violation type again while its clip is still recording is added to that record (`merged_events`) instead of creating new files. The clip is extended to at most 30 s.
  - Different violations at the same time each get their own clip.
  - The existing modules already log one incident per continuous violation, so a phone held up for a minute gives one record.
- **Never blocks detection:** in the camera loop the recorder only copies at most 15 frames a second. JPEG and video encoding and the JSON writes run on a background thread.
- **When the exam ends** (Q or termination), every clip still recording is finished with the frames available and marked `"video_note": "truncated: ..."`. The program waits until all files are written, then releases the writer.
- **`violations.json`** has one record per violation: `violation_id` (V001…), `violation_type`, `event_type`, `timestamp`, `student_id`, `exam_id`, `session_id`, `screenshot`, `video`, `confidence` (phone), `score`, `details`, `video_status`, `seconds_before` / `seconds_after`, `video_codec`, `review_status: "PENDING"`. It's rewritten atomically and continues numbering across runs.
- **Settings** (`config.py`): `evidence_enabled`, `evidence_dir` (`image/`), `evidence_pre_seconds` (5), `evidence_post_seconds` (7), `evidence_fps` (15), `evidence_max_clip_seconds` (30), `evidence_jpeg_quality` (95).
- **Privacy:** these files contain the student's face and surroundings. Tell students that violations are recorded, keep the `image/` folder access-restricted, and delete evidence once it has been reviewed, according to your institution's rules. The folder isn't encrypted.

## Running the combined program (previous single-process mode)

`main.py` still runs both stages in one process, kept so existing setups keep working. For the separated workflow, use the two programs above.

```powershell
python main.py
```

| Option | Effect |
|---|---|
| `--reference PATH` | Registered student photo (default `image/test2.jpeg`) |
| `--camera N` | Webcam index (default 0) |
| `--interval SECONDS` | Length of the verification interval, one random check in each (default 300) |
| `--log-file PATH` | Event log (default `logs/examora_events.csv`) |
| `--no-pad` | Disable passive PAD, to test the fail-safe. The exam can then never start. |
| `--yaw-sign -1` | Use this if your camera driver already mirrors the image (see Calibration) |
| `--no-phone` | Disable mobile phone detection |
| `--no-gaze` | Disable eye tracking |

### Keyboard controls (preview window)

| Key | Action |
|---|---|
| **Q** | Quit (or close the window) |
| **D** | Toggle the debug overlay (landmarks, yaw value, PAD state) |
| **R** | Proctor retry: only in the BLOCKED state, after pre-exam attempts are used up. Logged as `PROCTOR_RESET`. |

### Calibration (recommended before real use)

```powershell
python -m examora.calibrate
```

This shows the live yaw ratio and the PAD live probability for your camera and room:

- Turn your head to **your** left. The yaw value should become clearly **positive** (above 0.22). If it goes negative, run the app with `--yaw-sign -1`.
- Watch the PAD probability while sitting normally. If a genuine live face regularly drops below `pad_live_threshold` (0.95) on any frame, the exam can't start. Record real numbers with `python -m examora.padprobe --label live`, and then with a phone photo (`--label phone`). Only change the threshold if the live and attack scores are clearly separated, and never lower it blindly.

---

## Configuration

All settings live in `examora/config.py` (`Settings`) with comments. The main ones:

| Setting | Default | Purpose |
|---|---|---|
| `reference_image` | `image/test2.jpeg` | Registered photo (must contain exactly one face) |
| `identity_check_interval` | 300 s | Interval length; one check at a random moment in each |
| `verification_min_gap_seconds` / `verification_end_margin_seconds` | 15 / 10 s | Random moment ≥ 15 s after the previous check and ≥ 10 s before the interval ends |
| `verification_face_wait_seconds` / `verification_max_retries` | 10 s / 3 | No clear face at the moment: wait, then retry; after 1 + 3 attempts → `VERIFICATION_MISSED` |
| `mismatch_confirmation_run` | True | A FAILED check is confirmed by a second run before `REVIEW_REQUIRED` |
| `no_face_grace_seconds` / `multiple_face_grace_seconds` | 5 / 3 s | Grace periods before an incident |
| `multiple_face_terminate_seconds` | 10 s | More than one face continuously this long → `EXAM_TERMINATED` (`None` disables it) |
| `mismatch_retries` / `confirmed_mismatches_required` | 2 / 2 | Fresh-frame retries; mismatches needed to confirm |
| `pad_frames` / `pad_live_threshold` / `pad_spoof_threshold` | 5 / 0.95 / 0.35 | Passive PAD: LIVE needs **every** frame ≥ 0.95; SPOOF if the mean ≤ 0.35 |
| `pad_static_feed_max_diff` | 0.25 | Frozen-frame detection |
| `pre_exam_challenge_required` | True | First validation always includes the head-turn challenge |
| `continuity_max_gap_seconds` / `continuity_max_jump` | 0.5 s / 0.6 | Face-swap protection during a run |
| `challenge_on_suspicion_during_exam` | True | Conditional challenge after UNCERTAIN/SPOOF during the exam |
| `challenge_yaw_threshold` / `frontal_yaw_max` | 0.22 / 0.10 | Head-turn thresholds |
| `challenge_timeout_seconds` / `challenge_max_attempts` | 10 s / 2 | Challenge limits |
| `max_pre_exam_attempts` | 3 | Then BLOCKED until a proctor reset |
| `failed_recheck_seconds` / `inconclusive_recheck_seconds` | 10 / 15 s | Confirmation run after a FAILED check / retry after an INCONCLUSIVE one (same interval) |

Paths are resolved from the project folder, so the app works from any working directory.

---

## Behaviour monitoring: phone detection and eye tracking

Both modules are **independent of each other and of the face/identity pipeline**. They don't open a camera: `app.py` hands each frame it already read to a one-slot `LatestFrame`. Each module has **its own background thread** that takes the newest frame it hasn't seen yet and skips the rest, so a slow model never makes the preview lag. They only analyse frames while the exam is in **MONITORING**. Eye tracking is also paused during a head-turn challenge, because the student is asked to look away then. The detection modules themselves never save images. **Program 2** saves a screenshot and a short video **only for registered violations**; see [Violation evidence](#violation-evidence-program-2). Program 1 saves no images.

Like the existing face incidents, they **never end the exam**. They log one `INCIDENT` row when the behaviour is confirmed and one `INFO` row, with its duration, when it ends, and they show a red banner in the preview while it lasts. There is no warning counter or automatic termination in this project, and the new modules don't add one.

If a model or `mediapipe` is missing, only that module is disabled: a `MODEL_INIT_FAILED` row is logged and the exam and the other checks run as before.

### Mobile phone detection (`phone.py`)

- **Model:** YOLO11n trained on COCO, exported to ONNX at **480×640**, the webcam's own shape, so no compute is wasted on padding. It runs with the existing `onnxruntime`, so no PyTorch is needed, and looks only for COCO class 67, "cell phone".
- **How it runs:**
  - on its own thread, at a configurable rate (`phone_interval_seconds`, default 4 per second; frames in between are skipped, never queued);
  - with 1 onnxruntime thread, so the preview loop and ArcFace aren't starved;
  - on CPU by default, selectable with `phone_execution_provider` (see GPU below);
  - the ONNX session is released at shutdown.
- **Starting an event:**
  - the phone must score ≥ `phone_confidence_threshold` (0.40) in **3 of the last 5** detections;
  - those hits must be **in the same place** (`phone_max_jump`), so scattered one-off boxes never add up;
  - a box is dropped if the same box scores higher as a remote, mouse, keyboard, book or laptop;
  - tiny boxes are ignored.
- **Keeping an event alive (hysteresis):** an event that has started continues down to `phone_track_threshold` (0.30), so a phone turned slightly in the hand doesn't end it and then start a new one.
- **Cooldown: one warning per continuous event.**
  - After 3 s without a phone, the red banner goes off.
  - If the phone comes back within `phone_cooldown_seconds` (15 s), it's the **same event**: no second `PHONE_DETECTED`, no second warning.
  - The event closes (`PHONE_CLEARED`) after 15 s without a phone.
- **Logged:**
  - `PHONE_DETECTED`: violation type "Mobile Phone Detected", timestamp, confidence (`score`), box, how many detections confirmed it, and the identity **verification status** at that moment (for example "last identity check PERIODIC PASSED (MATCH) 42s ago").
  - `PHONE_CLEARED`: total **duration** (`score`), number of detections, peak and mean confidence, merged re-appearances, and the verification status.
  - The detector stores no image itself; Program 2's evidence recorder saves the screenshot and clip.

**How the defaults were chosen.** Measured on COCO val2017, single frames, 214 images with phones, 427 with look-alike objects (remote, mouse, keyboard, book, laptop) but no phone, and 200 others:

| Model, input, threshold | Phones found (≥ 1% of image) | False alarm: look-alike images | False alarm: other images | CPU, 1 thread |
|---|---|---|---|---|
| previous: yolo11n 640×640 @0.45 | 56.7% | 1.4% | 0.0% | 102 ms |
| **default: yolo11n 480×640 @0.40** | **58.8%** | **0.9%** | 0.5% | **68–78 ms** |
| yolo11s 480×640 @0.40 | 67.0% | 2.1% | 0.0% | ~205 ms |
| yolo11s 480×640 @0.50 | 59.8% | 1.9% | 0.0% | ~205 ms |

- **Choosing a model:** YOLO11s finds more phones but raises more look-alike false alarms and costs 3× the CPU. Use it (`phone_model = models/yolo11s_480x640.onnx`) if missed phones matter more to you than false alarms, ideally with a GPU.
- **The look-alike rule:** it removed only 1 false box in this test. YOLO already separates those classes well. It costs nothing, so it stays.
- **What these numbers don't show:** multi-frame confirmation removes *flickering* false boxes. It can't remove a *static* look-alike object that scores the same in every frame, which is why the per-frame false-alarm rate is the number that matters.
- **Caveat:** COCO photos aren't webcam exam scenes. Confirm with `behaviourtest --feature phone` in your rooms.

**GPU.** `phone_execution_provider = "cuda"` needs `onnxruntime-gpu` with CUDA/cuDNN, and `"directml"` needs `onnxruntime-directml`. **Both replace** the `onnxruntime` package that DeepFace/ArcFace also uses, so test ArcFace again (`python -m examora.selfcheck`) after switching. If the provider isn't installed, the module falls back to CPU, and the log line `BEHAVIOUR_MODELS_READY` shows which provider is in use. Only the CPU path was tested here; this machine's RTX 3050 was not used.

### Eye tracking (`gaze.py`)

- **Model:** MediaPipe Face Landmarker, which is the Face Mesh model: 478 points including both irises, plus blendshapes.
- **What it measures:** head yaw (the same ratio as the head-turn challenge), iris position between the eye corners, head pitch, and the eye-down/up and blink blendshapes.
- **Gaze = head + eyes.** A head turned left with the eyes still on the screen cancels out and is not flagged.
- **Per-student baseline:** the first **3 s** of monitoring set the "looking at the screen" position, because a laptop camera sits above the screen and an external one may be off to the side. All limits are relative to it.
- **Directions:** each sample is classified `CENTER`, `LEFT`, `RIGHT`, `DOWN`, `UP` or `AWAY` (head turned far), or `CLOSED` for a blink.
- **Blinks and natural eye movement:**
  - a blink is neutral: it neither counts as looking away nor resets the timer;
  - eyes closed for longer than **1 s** count as `DOWN`;
  - a look back at the screen shorter than **0.8 s** doesn't reset the timer, so flicking back can't hide a long look away;
  - glances shorter than the limits below never produce a warning or a log row.
- **Time limits** (configurable): `LEFT`/`RIGHT` 4 s, `DOWN` 6 s, `AWAY` 3 s. `UP` (thinking) is not flagged by default.
- **Logged:** `GAZE_AWAY` (`result` = main direction, `score` = seconds so far, plus a per-direction breakdown), then `GAZE_RETURNED` with the total duration.

### Installing

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==1.2.3
.\.venv\Scripts\python.exe -m pip install absl-py==2.5.1 flatbuffers==25.12.19 certifi matplotlib==3.11.2
```

`--no-deps` matters. MediaPipe declares `opencv-contrib-python`, which would overwrite the `cv2` package of `opencv-python` 4.11, and with it the OpenCV build used for YuNet and Haar face detection. The face landmarker doesn't need it. `matplotlib` is needed only because MediaPipe imports it at start-up.

### Getting the models

| File | Size | How |
|---|---|---|
| `models/face_landmarker.task` | 3.7 MB | downloaded by `python -m examora.fetch_models` from Google's MediaPipe model storage |
| `models/yolo11n_480x640.onnx` | 10.7 MB | default phone model, exported once from Ultralytics' `yolo11n.pt` (see below) |
| `models/yolo11s_480x640.onnx` | 38 MB | optional, more accurate phone model (`yolo11s.pt`) |

Ultralytics publishes PyTorch weights only. Export the ONNX file **once**, in a separate throw-away venv, so PyTorch never enters the exam environment:

```powershell
python -m venv $env:TEMP\yolo-export
& $env:TEMP\yolo-export\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $env:TEMP\yolo-export\Scripts\python.exe -m pip install ultralytics onnx onnxslim
.\.venv\Scripts\python.exe -m examora.fetch_models --export-with $env:TEMP\yolo-export\Scripts\python.exe
```

This exports both sizes at the webcam's shape (`--variants yolo11n` exports only the default). You can delete the export venv afterwards.

### Testing each feature on its own (live webcam, nothing saved or logged)

```powershell
python -m examora.behaviourtest --feature phone
python -m examora.behaviourtest --feature gaze
```

- **Phone:**
  1. Hold a phone in view, next to your face, at your ear, and low in front of you. A red box with its confidence appears on each detection, and the banner and `[PHONE_DETECTED]` appear after 3 of 5 detections.
  2. Hide the phone for more than 3 s, then show it again within 15 s: `phone hidden` / `phone resumed` are printed, but no second `PHONE_DETECTED`.
  3. Hide it for more than 15 s: `[PHONE_CLEARED]` is printed with the total duration.
  4. Then hold up a TV remote, a calculator, a wallet and a mouse: they should not confirm. If one does, raise `phone_confidence_threshold` in steps of 0.05.
- **Gaze:** look at the screen for the first 3 s (calibration, press **C** to redo it).
  1. Blink and glance around: the direction changes but no warning appears.
  2. Look left for more than 4 s: the warning appears and `GAZE_AWAY LEFT` is printed.
  3. Look back: `GAZE_RETURNED` is printed with the duration.
  4. Repeat for down (6 s) and for turning your head fully away (3 s).

  The grey line shows the raw features, to tune the `gaze_*` limits for your camera. If LEFT and RIGHT are swapped, your camera mirrors the image: set `yaw_sign = -1.0`, which also fixes the head-turn challenge.

Unit tests without webcam or models: `python -m unittest tests.test_phone tests.test_gaze tests.test_behaviour tests.test_schedule tests.test_modules -v` (`test_modules` checks each module on its own, the controller, a crashing module not stopping the others, and that exactly one webcam is opened and released).

### Testing the random re-verification

- **Unit tests** (`tests/test_schedule.py`, plus the monitoring tests in `tests/test_session.py`). They simulate 2-hour exams on a fake clock and check that:
  - every interval gets exactly one check, at a time inside it, and the times vary and cover the interval;
  - sessions don't repeat each other's times;
  - nothing is shown or logged in advance;
  - retries keep the drawn time;
  - a mismatch needs a confirmation run;
  - no face leads to retries and then `VERIFICATION_MISSED`;
  - a second face aborts the run and it's retried.
- **Live, with short intervals:** `python main.py --interval 60` gives one random check per minute. After the pre-exam verification, sit normally and watch `logs/examora_events.csv`: one `VERIFICATION_COMPLETED … interval N done` row per minute, each at a different time. Then:
  - leave the camera at a check: `VERIFICATION_DELAYED`, retries, then `VERIFICATION_MISSED`;
  - let another person sit down: two failed runs, then one `REVIEW_REQUIRED`.

### Settings (`config.py`)

| Setting | Default | Purpose |
|---|---|---|
| `phone_detection_enabled` / `gaze_tracking_enabled` | True / True | Turn a module off (also `--no-phone` / `--no-gaze`) |
| `phone_model` | `models/yolo11n_480x640.onnx` | `yolo11s_480x640.onnx` = more phones found, more CPU |
| `phone_confidence_threshold` / `phone_track_threshold` | 0.40 / 0.30 | Score to start an event / to keep a started event alive |
| `phone_confirm_hits` / `phone_confirm_window` / `phone_max_jump` | 3 / 5 / 1.5 | Confirmed when seen in K of the last N detections, at the same place. K = N for strictly consecutive frames. |
| `phone_lookalike_classes` | 63, 64, 65, 66, 73 | Drop a box that scores higher as laptop / mouse / remote / keyboard / book |
| `phone_clear_seconds` / `phone_cooldown_seconds` | 3 / 15 s | Banner off / event closed. A re-appearance before the cooldown is the same event. |
| `phone_interval_seconds` / `phone_inference_threads` | 0.25 s / 1 | Detection rate and CPU use |
| `phone_execution_provider` | `cpu` | `cpu`, `cuda`, `directml` or `auto` |
| `gaze_side_seconds` / `gaze_down_seconds` / `gaze_away_seconds` / `gaze_up_seconds` | 4 / 6 / 3 / 8 s | Continuous time off-screen before an incident |
| `gaze_flagged_directions` | LEFT, RIGHT, DOWN, AWAY | Add `"UP"` to flag looking up |
| `gaze_return_tolerance_seconds` | 0.8 s | Shorter looks back don't end an episode |
| `gaze_calibration_seconds` | 3 s | Baseline period at the start of monitoring |
| `gaze_head_yaw_limit` / `gaze_iris_limit` / `gaze_head_pitch_limit` / `gaze_eye_vertical_limit` | 0.30 / 0.12 / 0.15 / 0.35 | How far from the baseline counts as off-screen |
| `gaze_away_yaw` | 0.55 | Head turned this far = AWAY |
| `gaze_blink_threshold` / `gaze_eyes_closed_seconds` | 0.5 / 1 s | Blink detection; closed longer counts as DOWN |

### Performance (measured on this machine, 16 logical cores, CPU only)

Measured in a 70-second run with everything active: YuNet multiple-face detection, random ArcFace checks, phone detection and eye tracking.

- **Per-model cost:** YOLO11n 480×640 takes 68–78 ms per detection on its own, and 120–130 ms while everything else runs. The face landmarker takes about 15 ms per sample.
- **Preview loop:** a median of 22–24 ms per frame and a p95 of 32–36 ms, against 18–20 ms (p95 21–26 ms) with both modules off. Phone detection accounts for most of the p95 increase.
- **What that means:** the camera keeps only the newest frame, so a slow frame is dropped (about 28 instead of 30 fps at worst) rather than building up lag.
- **ArcFace:** identity checks took the same time with and without the modules.
- **Things that didn't help:** a lower detection rate barely changed the p95, and limiting OpenCV's threads made it worse (p95 47 ms), so OpenCV's defaults are untouched.

---

## Event log

`logs/examora_events.csv` has these columns:

`timestamp, session_id, event_type, category, phase, result, score, details`

| Category | Meaning |
|---|---|
| `INFO` | Normal life-cycle events |
| `CHECK` | Result of a verification step |
| `INCIDENT` | Something for a proctor to review. **Not proof of misconduct.** |
| `TECHNICAL` | Failure of the system itself. **Never reported as an identity mismatch.** |

Event types:

- **Session:** `SESSION_STARTED`, `SESSION_ENDED`, `MODELS_READY`, `MONITORING_STARTED`, `PROCTOR_RESET`
- **Face presence** (logged once per change, never per frame): `FACE_DETECTED`, `FACE_MISSING`, `MULTIPLE_FACES`, `MULTIPLE_FACES_CLEARED`
- **Runs:** `VERIFICATION_STARTED`, `VERIFICATION_COMPLETED`, `VERIFICATION_DELAYED`, `VERIFICATION_MISSED` (incident: no conclusive check possible in an interval), `EXAM_START_APPROVED`, `EXAM_START_BLOCKED`, `REVIEW_REQUIRED`, `EXAM_TERMINATED` (incident: the 10-second multiple-face rule ended the exam). During the exam, `VERIFICATION_STARTED` names the interval and attempt. Each interval ends with one `VERIFICATION_COMPLETED` row giving its result and the random time used, written only after the check has run.
- **Liveness:** `LIVENESS_PASS`, `LIVENESS_FAIL`, `LIVENESS_UNCERTAIN`, `LIVENESS_UNAVAILABLE`
- **Challenge:** `CHALLENGE_REQUESTED`, `CHALLENGE_PASSED`, `CHALLENGE_FAILED`, `CHALLENGE_UNAVAILABLE`
- **Identity:** `IDENTITY_MATCH`, `IDENTITY_MISMATCH`, `IDENTITY_ERROR`
- **Behaviour:** `BEHAVIOUR_MODELS_READY`, `PHONE_DETECTED` (incident), `PHONE_CLEARED`, `GAZE_CALIBRATED`, `GAZE_AWAY` (incident), `GAZE_RETURNED`
- **Technical:** `CAMERA_ERROR`, `INVALID_FRAME`, `MODEL_INIT_FAILED`, `REFERENCE_IMAGE_ERROR`, `CONFIG_ERROR`, `DETECTOR_FALLBACK`

`score` holds the mean PAD live probability for liveness rows, the best ArcFace cosine distance for identity rows, and the peak yaw for challenge rows. For behaviour rows it holds the peak YOLO confidence (`PHONE_DETECTED`), or the duration in seconds (`PHONE_CLEARED`, `GAZE_AWAY`, `GAZE_RETURNED`, where `result` is the direction).

**Legacy log.** The old `exam_violations.csv` mixed two formats. It was backed up byte for byte to `backups/exam_violations_backup_2026-10-24.csv` and converted into `logs/legacy_events_migrated.csv` (session_id `legacy`, original event name kept in `details`). The original file is unchanged. To re-run the conversion: `python -m examora.migrate_log` (it refuses to overwrite an existing destination).

---

## Tests

```powershell
python -m unittest discover -s tests -t . -v
```

`tests/test_programs.py` runs **both programs end to end** with a fake webcam and fake models. For Program 1 it covers:
- success, including Program 1 run as a **separate process** that ends by itself with no thread left;
- spoof, wrong person, retry with R, and quit;
- refusing to start while another camera program runs.

For Program 2 it covers:
- running alone with all four modules in test mode;
- the 10-second termination rule.

The unit tests need no webcam and no models. They cover configuration, logging and migration, the verification flow (every branch, including uncertain and error states), scheduling and incident de-duplication, the head-turn challenge, PAD classification, identity decisions, and the worker (no overlapping jobs, fresh frames per retry).

Optional integration tests, skipped by default:

```powershell
$env:EXAMORA_RUN_MODEL_TESTS = "1"     # real ArcFace / Fasnet / YuNet (may download weights)
$env:EXAMORA_RUN_WEBCAM_TESTS = "1"    # opens webcam index 0
python -m unittest tests.test_optional_hardware -v
```

---

## Limitations (please read)

- **Nothing here is perfectly accurate.** ArcFace can falsely match or reject, especially with poor lighting, glasses, large pose changes or an old reference photo. The default threshold (cosine 0.68) is DeepFace's general value, not tuned for your students.
- **The PAD model is not strong enough to guarantee photo or screen detection.** DeepFace's Fasnet is Minivision's lightweight Silent-Face-Anti-Spoofing MiniFASNet: a single RGB frame, 80×80 input, trained on its authors' data. Single-frame RGB PAD models are known to generalise poorly to unseen cameras, screens and print quality. Measured in this workspace:
  - **Live webcam sessions:** 0.994–0.999 on every frame.
  - **The phone-photo session** that was wrongly accepted: 0.47–0.93. The new 0.95 every-frame rule rejects it.
  - **A digital crop of a photo:** 0.996, which would pass on PAD alone. Only the frozen-frame check stopped it.

  The 0.95 threshold is calibrated from **one** attack session. Record more with `python -m examora.padprobe --label live|phone|print`, and treat PAD as one signal among several.
- **Recommended for real exams:** a presentation-attack-detection solution that has been independently evaluated against ISO/IEC 30107-3 (for example iBeta Level 1/2 tested). Options include commercial face-liveness services or SDKs, such as Azure AI Face liveness detection, AWS Rekognition Face Liveness, FaceTec or iProov, or an IR/depth camera. A stronger open model, for example one trained on CelebA-Spoof such as a CDCN-family network, could replace `PassiveLivenessChecker`, but it must be evaluated on your own cameras first. Swapping the model only requires implementing `load()`, `live_probability()` and `assess()` in `examora/liveness.py`.
- **The head-turn challenge raises the bar but isn't bulletproof.** A flat printed photo can't produce the 3D nose-to-eye shift it measures. A recorded or deepfake video that turns the right way, or a 3D mask, can still pass. The random direction makes a pre-recorded replay harder (about a 50% guess per attempt), not impossible.
- **Injection attacks** (a virtual camera feeding synthetic video) are only partly covered by the frozen-frame check. Detecting virtual cameras is outside this module.
- **What has been tested, and how.**
  - A live webcam session with the earlier conditional flow passed PAD (0.999) and ArcFace (0.405).
  - The mandatory challenge was tested through the real entry point (`tests/test_app_entry.py`) using fake camera, detector and model data, and headlessly with the real models and a static photo (correctly blocked).
  - The head-turn challenge has **not** yet been completed by a live person, so its left/right direction and the 0.22 threshold are unverified on real hardware. Run `python -m examora.calibrate` and a trial session first.
- **Same-person continuity is geometric only.** A run is aborted if the face disappears for more than 0.5 s (0.8 s during the head turn) or jumps between frames. A smooth, well-timed swap that stays in the same spot isn't detected, because faces aren't compared frame to frame with embeddings.
- Only one registered photo is supported, and there is no database or audio monitoring.
- **Phone detection is a COCO "cell phone" detector, not a cheating detector.**
  - It misses phones that are mostly hidden, seen edge-on, or below the camera's view.
  - It can occasionally fire on phone-like objects (a calculator, a remote, a dark wallet).
  - On COCO photos the default model finds about 59% of phones of webcam-relevant size *in a single frame*. A phone held up for a few seconds is seen in many frames, but a phone kept mostly out of view can be missed. Accuracy on real phones in your rooms has **not** been measured yet: run `python -m examora.behaviourtest --feature phone` first.
- **One random check per interval is predictable in one way.** Once the check for an interval has happened, the student can infer that no further *scheduled* check comes before the next interval starts. That's inherent to "exactly one per 5-minute interval". Face-presence, multiple-face, phone and gaze monitoring keep running all the time, which covers that window.
- **Eye tracking is an estimate from a normal webcam.**
  - Glasses, strong reflections, low light, very dark or very light irises, and heads tilted to the side reduce accuracy.
  - Looking down at the keyboard is normal. That's why `DOWN` has the longest limit.
  - The signs and limits were checked with unit tests and on still photos only. Live tuning with `behaviourtest --feature gaze` is recommended before real exams.
  - A face that MediaPipe can't find counts as neutral. Absence is already covered by `FACE_MISSING`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CAMERA_ERROR … could not be opened` | Close other apps using the camera (Teams, Zoom, browser), check Windows **Settings → Privacy → Camera**, or try `--camera 1`. |
| `REFERENCE_IMAGE_ERROR` | The photo is missing, unreadable, or doesn't contain exactly one detectable face. Use a clear, frontal, well-lit photo. |
| "EXAM CANNOT START: Passive anti-spoofing unavailable" | The PAD weights couldn't be downloaded or loaded. Run `python -m examora.selfcheck` while online. There is deliberately no bypass. |
| `DETECTOR_FALLBACK` / challenge unavailable | YuNet weights are missing. Run `python -m examora.selfcheck` to download them. |
| Challenge says you turned the wrong way | Your camera mirrors the image. Use `--yaw-sign -1` (confirm with `python -m examora.calibrate`). |
| Asked for a challenge during the exam | PAD was UNCERTAIN at a scheduled check (a frame below 0.95). Improve lighting and face the camera. (The challenge before the exam is always required.) |
| "passive PAD uncertain; a LIVE result is required" | At least one of the 5 frames scored below 0.95. Improve lighting (light in front of you, not behind), sit 40–70 cm from the camera, then measure with `python -m examora.padprobe --label live`. |
| "face continuity broken" | The face left the picture or jumped during verification. Stay in view until the check finishes. |
| "EXAM CANNOT START: Mandatory head-turn challenge unavailable" | YuNet weights are missing. Run `python -m examora.selfcheck` while online. |
| "IMAGE TOO DARK / BLURRY / FACE TOO SMALL" | Improve lighting, clean the lens, sit closer (face at least 110 px wide). |
| Log file not updating | The CSV is open in Excel (Windows locks it). Close it; write failures are printed to the console. |
| Weights download fails behind a proxy | Download the files listed in the self-check output manually into `%USERPROFILE%\.deepface\weights`. |
