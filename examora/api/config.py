"""
api/config.py
=============
Server settings, read from environment variables (never from the browser).
The AI settings themselves (models, thresholds, rules) stay in examora/config.py.

  EXAMORA_API_KEY            secret shared with the main backend (required unless
                             EXAMORA_DEV_MODE=1). Never give it to the browser.
  EXAMORA_DEV_MODE           1 = local development: API key "dev-key" if none is set,
                             test-mode intervals allowed. Never in production.
  EXAMORA_ALLOWED_ORIGINS    comma-separated website origins allowed to open the
                             WebSocket and call the API from a browser
                             (e.g. https://examora.example.com). Empty = no browser origin.
  EXAMORA_DATA_DIR           private folder for session files and evidence
                             (default: <project>/server_data). Never serve it statically.
  EXAMORA_MAX_SESSIONS       students processed at the same time (default 4)
  EXAMORA_WEBHOOK_URL        main-backend URL that receives warning events (optional)
  EXAMORA_WEBHOOK_SECRET     HMAC-SHA256 key for the X-Examora-Signature header
  EXAMORA_REQUIRE_PRE_EXAM   1 (default) = monitoring starts only after a passed
                             pre-exam verification of the same student and exam
  EXAMORA_ALLOW_TEST_MODE    1 = sessions may ask for a short validation interval
  EXAMORA_DEV_REFERENCE      dev only: registered photo used when none is uploaded
  EXAMORA_TOKEN_TTL          seconds a client token may be used to connect (default 900)
  EXAMORA_RECONNECT_GRACE    seconds a monitoring session waits for the browser to
                             reconnect before it is stopped (default 60)
  EXAMORA_RESULT_TTL         seconds finished sessions stay queryable (default 3600)
  EXAMORA_MAX_FRAME_BYTES    largest accepted frame (default 1000000 = 1 MB JPEG)
  EXAMORA_PRELOAD            1 (default) = load the shared models at start-up
  EXAMORA_SHARE_PHONE_MODEL  1 (default) = one YOLO11 session for all students
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from ..config import PROJECT_ROOT


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _number(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else float(value)


@dataclass
class ServerConfig:
    api_key: str = ""
    dev_mode: bool = False
    allowed_origins: Tuple[str, ...] = ()
    data_dir: Path = PROJECT_ROOT / "server_data"
    max_sessions: int = 4
    webhook_url: str = ""
    webhook_secret: str = ""
    require_pre_exam: bool = True
    allow_test_mode: bool = False
    dev_reference: Optional[Path] = None
    token_ttl_seconds: float = 900.0
    reconnect_grace_seconds: float = 60.0
    result_ttl_seconds: float = 3600.0
    max_frame_bytes: int = 1_000_000
    max_reference_bytes: int = 5_000_000
    auth_timeout_seconds: float = 10.0
    stream_gap_log_seconds: float = 3.0       # a gap this long between frames is logged
    preload_models: bool = True
    share_phone_model: bool = True
    settings_overrides: dict = field(default_factory=dict)   # tests / special deployments

    @classmethod
    def from_env(cls) -> "ServerConfig":
        dev = _flag("EXAMORA_DEV_MODE", False)
        key = os.environ.get("EXAMORA_API_KEY", "").strip()
        if not key and dev:
            key = "dev-key"
        if not key:
            raise RuntimeError("EXAMORA_API_KEY is not set. Set a long random secret (shared "
                               "with the main backend only), or EXAMORA_DEV_MODE=1 for local tests.")
        origins = tuple(o.strip().rstrip("/") for o in
                        os.environ.get("EXAMORA_ALLOWED_ORIGINS", "").split(",") if o.strip())
        reference = os.environ.get("EXAMORA_DEV_REFERENCE", "").strip()
        data_dir = os.environ.get("EXAMORA_DATA_DIR", "").strip()
        return cls(
            api_key=key,
            dev_mode=dev,
            allowed_origins=origins,
            data_dir=Path(data_dir).resolve() if data_dir else cls.data_dir,
            max_sessions=int(_number("EXAMORA_MAX_SESSIONS", 4)),
            webhook_url=os.environ.get("EXAMORA_WEBHOOK_URL", "").strip(),
            webhook_secret=os.environ.get("EXAMORA_WEBHOOK_SECRET", "").strip(),
            require_pre_exam=_flag("EXAMORA_REQUIRE_PRE_EXAM", True),
            allow_test_mode=_flag("EXAMORA_ALLOW_TEST_MODE", dev),
            dev_reference=Path(reference).resolve() if reference and dev else None,
            token_ttl_seconds=_number("EXAMORA_TOKEN_TTL", 900.0),
            reconnect_grace_seconds=_number("EXAMORA_RECONNECT_GRACE", 60.0),
            result_ttl_seconds=_number("EXAMORA_RESULT_TTL", 3600.0),
            max_frame_bytes=int(_number("EXAMORA_MAX_FRAME_BYTES", 1_000_000)),
            preload_models=_flag("EXAMORA_PRELOAD", True),
            share_phone_model=_flag("EXAMORA_SHARE_PHONE_MODEL", True),
        )
