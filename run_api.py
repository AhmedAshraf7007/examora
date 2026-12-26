"""
Start the Examora AI service (FastAPI). The website sends the camera frames; this
server never opens a webcam.

    # development (API key "dev-key", any browser origin, test-mode intervals allowed)
    $env:EXAMORA_DEV_MODE = "1"
    python run_api.py

    # production-like
    $env:EXAMORA_API_KEY = "<long random secret shared with the main backend>"
    $env:EXAMORA_ALLOWED_ORIGINS = "https://examora.example.com"
    python run_api.py --host 0.0.0.0 --port 8000 --ssl-certfile cert.pem --ssl-keyfile key.pem

Always ONE worker process: sessions live in this process's memory (see docs/API.md).
"""

import argparse

import uvicorn

from examora.api.config import ServerConfig
from examora.api.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Examora AI service (FastAPI + WebSocket)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ssl-certfile", help="TLS certificate (serves https:// and wss://)")
    parser.add_argument("--ssl-keyfile", help="TLS private key")
    args = parser.parse_args()
    config = ServerConfig.from_env()
    uvicorn.run(create_app(config), host=args.host, port=args.port, workers=1,
                ws_max_size=config.max_frame_bytes + 512 * 1024,   # base64 frames are ~4/3 larger
                ws_ping_interval=20, ws_ping_timeout=20,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile)


if __name__ == "__main__":
    main()
