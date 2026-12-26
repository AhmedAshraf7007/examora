"""
api/webhook.py
==============
Pushes warning events to the main backend (optional: EXAMORA_WEBHOOK_URL).

* One background thread, a bounded queue: a slow or offline backend can never
  slow the AI down; when the queue is full the oldest events are kept and new
  ones are counted as dropped (the backend can still pull them from the API).
* Every request carries X-Examora-Signature: sha256=<HMAC of the raw body with
  EXAMORA_WEBHOOK_SECRET>, and X-Examora-Event / X-Examora-Delivery headers.
* Up to 3 attempts per event (1 s, 3 s back-off).
* The payload never contains local file paths or images: evidence is fetched by
  the backend from the authenticated evidence endpoints.
"""

import hashlib
import hmac
import json
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Optional


class WebhookSender:
    def __init__(self, url: str, secret: str = "", max_queue: int = 1000, timeout: float = 5.0):
        self.url = url
        self.secret = secret.encode("utf-8")
        self.timeout = timeout
        self.queue: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=max_queue)
        self.sent = self.failed = self.dropped = 0
        self.last_error = ""
        self._thread = threading.Thread(target=self._run, name="WebhookSender", daemon=True)
        if url:
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def send(self, event: str, data: dict) -> None:
        if not self.url:
            return
        payload = {"event": event, "delivery_id": uuid.uuid4().hex,
                   "sent_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "data": data}
        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            self.dropped += 1

    def close(self, timeout: float = 5.0) -> None:
        if self._thread.is_alive():
            try:
                self.queue.put(None, timeout=timeout)
            except queue.Full:
                pass
            self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            payload = self.queue.get()
            if payload is None:
                return
            body = json.dumps(payload, default=str).encode("utf-8")
            headers = {"Content-Type": "application/json",
                       "X-Examora-Event": payload["event"],
                       "X-Examora-Delivery": payload["delivery_id"]}
            if self.secret:
                digest = hmac.new(self.secret, body, hashlib.sha256).hexdigest()
                headers["X-Examora-Signature"] = f"sha256={digest}"
            for attempt, pause in enumerate((1.0, 3.0, None)):
                try:
                    request = urllib.request.Request(self.url, body, headers, method="POST")
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        if 200 <= response.status < 300:
                            self.sent += 1
                            break
                        self.last_error = f"HTTP {response.status}"
                except (urllib.error.URLError, OSError, ValueError) as exc:
                    self.last_error = str(exc)
                if pause is None:
                    self.failed += 1
                    print(f"[WEBHOOK] {payload['event']} not delivered: {self.last_error}")
                else:
                    time.sleep(pause)
