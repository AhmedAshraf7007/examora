"""
api/server.py
=============
FastAPI service between the Examora website and the existing Python AI.

    Website (getUserMedia) --JPEG frames over WebSocket--> this server
        -> PreExamProcessor / ExamMonitoringProcessor (Program 1 / Program 2, unchanged AI)
        -> JSON results back over the WebSocket; warning events to the main backend.

This server NEVER opens a webcam (no cv2.VideoCapture): every frame comes from
the browser. See docs/API.md for the full protocol.

Who may call what
  * HTTP endpoints (except GET /health): the main backend only, header X-API-Key.
  * WebSockets: the student's browser, with the one-session client_token that the
    backend received when it created the session (first message: {"type": "auth"}).

Run:  python run_api.py            (or: uvicorn --factory examora.api.server:create_app)
"""

import asyncio
import hmac
import json
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect, WebSocketState

from ..config import DEFAULT_SETTINGS, PROJECT_ROOT
from ..programs.common import Devices
from .config import ServerConfig
from .models import ModelRegistry, api_worker
from .schemas import (MonitoringRequest, PreExamRequest, SessionCreated, SessionStatus,
                      StopRequest, ViolationList)
from .sessions import (MONITORING, PRE_EXAM, RECOMMENDED_FPS, ApiError, SessionManager,
                       decode_base64)
from .webhook import WebhookSender

# WebSocket close codes (4000-4999 are application codes)
WS_DONE = 1000            # final result sent
WS_UNAUTHORIZED = 4401
WS_FORBIDDEN_ORIGIN = 4403
WS_ALREADY_CONNECTED = 4409


def create_app(config: Optional[ServerConfig] = None,
               devices: Optional[Devices] = None) -> FastAPI:
    config = config or ServerConfig.from_env()
    devices = devices or Devices(worker=api_worker)
    base_settings = DEFAULT_SETTINGS.with_overrides(**config.settings_overrides)
    registry = ModelRegistry(base_settings, config.share_phone_model)
    webhook = WebhookSender(config.webhook_url, config.webhook_secret)
    manager = SessionManager(config, devices, registry, webhook)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if config.dev_mode:
            print("[EXAMORA] DEVELOPMENT MODE: do not use in production "
                  f"(API key {'from EXAMORA_API_KEY' if config.api_key != 'dev-key' else 'dev-key'})")
        if config.preload_models:
            threading.Thread(target=registry.warm_up, name="ModelWarmUp", daemon=True).start()
        else:
            registry.ready.set()

        async def reaper():
            while True:
                await asyncio.sleep(5)
                try:
                    await asyncio.to_thread(manager.reap)
                except Exception as exc:     # keep the reaper alive
                    print(f"[EXAMORA] reaper error: {exc}")

        task = asyncio.create_task(reaper())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.to_thread(manager.shutdown)

    app = FastAPI(title="Examora AI Proctoring Service", version="1.0.0",
                  description="Connects the Examora website camera to the existing Examora "
                              "AI (pre-exam verification and during-exam monitoring).",
                  lifespan=lifespan)
    app.state.manager = manager
    app.state.registry = registry
    app.state.config = config
    if config.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(config.allowed_origins),
                           allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-API-Key"])
    if config.dev_mode and (PROJECT_ROOT / "web").is_dir():
        # test page + browser client: http://127.0.0.1:8000/demo/demo.html (never in production)
        app.mount("/demo", StaticFiles(directory=PROJECT_ROOT / "web"), name="demo")

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status,
                            content={"status": "error", "error": exc.code, "message": exc.message})

    def key_valid(value: Optional[str]) -> bool:
        return bool(value) and hmac.compare_digest(value.encode(), config.api_key.encode())

    def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
        if not key_valid(x_api_key):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    backend = [Depends(require_api_key)]

    def created(session, token: str) -> SessionCreated:
        path = "/ws/pre-exam/" if session.program == PRE_EXAM else "/ws/exam-monitoring/"
        return SessionCreated(session_id=session.session_id, student_id=session.student_id,
                              exam_id=session.exam_id, program=session.program,
                              websocket_path=path + session.session_id, client_token=token,
                              token_expires_in=config.token_ttl_seconds,
                              recommended_fps=RECOMMENDED_FPS,
                              frame_width=session.settings.frame_width,
                              frame_height=session.settings.frame_height)

    def status(session) -> SessionStatus:
        last = session.last_view
        if last is not None:
            last = {k: v for k, v in last.items() if k != "new_violations"}
        return SessionStatus(session_id=session.session_id, student_id=session.student_id,
                             exam_id=session.exam_id, program=session.program,
                             state=session.state, connected=session.connected,
                             frames_processed=session.frames_processed,
                             frames_dropped=session.frames_dropped,
                             warnings_total=session.warnings_total,
                             final=session.final, last=last)

    # ---------------------------------------------------------------- HTTP
    @app.get("/health")
    def health(x_api_key: Optional[str] = Header(None)):
        body = {"status": "ok", "service": "examora-ai",
                "models_ready": registry.ready.is_set(), "models": registry.status,
                "active_sessions": manager.active_count, "max_sessions": config.max_sessions,
                "camera": "frames come from the website (no server webcam)"}
        if key_valid(x_api_key):           # details only for the backend
            body.update(model_errors=registry.errors, warm_up_seconds=round(registry.seconds, 1),
                        webhook={"enabled": webhook.enabled, "sent": webhook.sent,
                                 "failed": webhook.failed, "dropped": webhook.dropped})
        return body

    @app.post("/pre-exam", response_model=SessionCreated, dependencies=backend)
    def create_pre_exam(request: PreExamRequest):
        """Create a Program 1 session (face verification + anti-spoofing)."""
        return created(*manager.create_pre_exam(request))

    @app.get("/pre-exam/{session_id}", response_model=SessionStatus, dependencies=backend)
    def pre_exam_status(session_id: str):
        return status(manager.get(session_id))

    @app.post("/pre-exam/{session_id}/proctor-reset", dependencies=backend)
    def pre_exam_reset(session_id: str):
        """The existing proctor retry after 3 failed attempts (BLOCKED)."""
        return {"session_id": session_id, "reset": manager.proctor_reset(manager.get(session_id))}

    @app.post("/exam-monitoring", response_model=SessionCreated, dependencies=backend)
    def create_monitoring(request: MonitoringRequest):
        """Create a Program 2 session (during-exam monitoring)."""
        return created(*manager.create_monitoring(request))

    @app.post("/stop-monitoring", dependencies=backend)
    def stop_monitoring(request: StopRequest):
        """Stop a session safely: models released, evidence clips written; final result."""
        return manager.stop(manager.get(request.session_id), request.reason)

    @app.get("/sessions/{session_id}", response_model=SessionStatus, dependencies=backend)
    def session_status(session_id: str):
        return status(manager.get(session_id))

    @app.get("/sessions/{session_id}/violations", response_model=ViolationList,
             dependencies=backend)
    def session_violations(session_id: str):
        session = manager.get(session_id)
        return ViolationList(session_id=session.session_id, student_id=session.student_id,
                             exam_id=session.exam_id, violations=manager.violations(session))

    @app.get("/sessions/{session_id}/evidence/{violation_id}/{kind}", dependencies=backend)
    def evidence(session_id: str, violation_id: str, kind: str):
        """Download a screenshot (JPEG) or clip (MP4) so the backend can store it."""
        path = manager.evidence_file(manager.get(session_id), violation_id, kind)
        media = "image/jpeg" if kind == "screenshot" else "video/mp4"
        return FileResponse(path, media_type=media,
                            filename=f"{session_id}_{violation_id}_{kind}{path.suffix}")

    # ----------------------------------------------------------- WebSockets
    @app.websocket("/ws/pre-exam/{session_id}")
    async def ws_pre_exam(websocket: WebSocket, session_id: str):
        await stream(websocket, session_id, PRE_EXAM)

    @app.websocket("/ws/exam-monitoring/{session_id}")
    async def ws_monitoring(websocket: WebSocket, session_id: str):
        await stream(websocket, session_id, MONITORING)

    async def stream(websocket: WebSocket, session_id: str, program: str) -> None:
        origin = (websocket.headers.get("origin") or "").rstrip("/")
        if origin and not config.dev_mode and origin not in config.allowed_origins:
            await websocket.close(code=WS_FORBIDDEN_ORIGIN)
            return
        await websocket.accept()
        send_lock = asyncio.Lock()

        async def send(message: dict) -> None:
            async with send_lock:
                await websocket.send_text(json.dumps(message, default=str))

        try:
            first = await asyncio.wait_for(websocket.receive_text(), config.auth_timeout_seconds)
            hello = json.loads(first)
            token = hello.get("token") if hello.get("type") == "auth" else None
        except (asyncio.TimeoutError, ValueError, AttributeError, KeyError,
                WebSocketDisconnect, RuntimeError):
            await close(websocket, WS_UNAUTHORIZED)
            return
        try:
            session = manager.authenticate(session_id, token, program)
        except ApiError as exc:
            await send({"type": "error", "code": exc.code, "message": exc.message})
            await close(websocket, WS_UNAUTHORIZED)
            return

        loop = asyncio.get_running_loop()
        wake = asyncio.Event()
        try:
            manager.attach(session, lambda: loop.call_soon_threadsafe(wake.set))
        except ApiError as exc:
            await send({"type": "error", "code": exc.code, "message": exc.message})
            await close(websocket, WS_ALREADY_CONNECTED)
            return

        slot = {"data": None}
        try:
            await send(dict(session.ids(), type="ready", recommended_fps=RECOMMENDED_FPS,
                            frame_width=session.settings.frame_width,
                            frame_height=session.settings.frame_height))
            if session.final is not None:
                await send(dict(session.final, type="final"))
                return

            async def receiver():
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    data = message.get("bytes")
                    text = message.get("text")
                    if data is None and text:
                        try:
                            control = json.loads(text)
                        except ValueError:
                            await send({"type": "error", "code": "bad_message",
                                        "message": "text messages must be JSON"})
                            continue
                        kind = control.get("type") if isinstance(control, dict) else None
                        if kind == "ping":
                            await send({"type": "pong"})
                            continue
                        if kind != "frame" or not isinstance(control.get("image"), str):
                            await send({"type": "error", "code": "bad_message",
                                        "message": "expected a binary JPEG frame, "
                                                   "{type: frame, image: <base64>} or ping"})
                            continue
                        try:
                            data = decode_base64(control["image"])
                        except ApiError as exc:
                            await send({"type": "error", "code": exc.code,
                                        "message": exc.message})
                            continue
                    if data is None:
                        continue
                    session.frames_received += 1
                    if slot["data"] is not None:      # never queue: newest frame wins
                        session.frames_dropped += 1
                    slot["data"] = data
                    wake.set()

            async def processor():
                while True:
                    await wake.wait()
                    wake.clear()
                    if session.final is not None:
                        await send(dict(session.final, type="final"))
                        return
                    data, slot["data"] = slot["data"], None
                    if data is None:
                        continue
                    reply = await asyncio.to_thread(manager.process, session, data)
                    await send(reply)
                    if reply.get("type") == "final":
                        return

            tasks = [asyncio.create_task(receiver()), asyncio.create_task(processor())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                if not task.cancelled() and task.exception() is not None \
                        and not isinstance(task.exception(), (WebSocketDisconnect, RuntimeError)):
                    print(f"[EXAMORA] websocket {session_id}: {task.exception()!r}")
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            manager.detach(session)
            await close(websocket, WS_DONE)

    return app


async def close(websocket: WebSocket, code: int) -> None:
    if websocket.application_state != WebSocketState.DISCONNECTED \
            and websocket.client_state != WebSocketState.DISCONNECTED:
        try:
            await websocket.close(code=code)
        except (RuntimeError, WebSocketDisconnect):
            pass
