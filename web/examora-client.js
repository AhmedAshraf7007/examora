/*
 * examora-client.js - browser side of the Examora AI integration.
 *
 * The website owns the camera (getUserMedia). This client captures frames from
 * the <video> element with a canvas, sends them as JPEG over a WebSocket to the
 * Examora AI service (FastAPI), and hands every AI result back to the page.
 * No framework needed; works as a plain <script> or an ES module.
 *
 *   const client = new ExamoraCameraClient({
 *     aiServerUrl: "wss://ai.examora.example",        // ws://127.0.0.1:8000 in development
 *     websocketPath: session.websocket_path,          // from YOUR backend (it called POST /pre-exam)
 *     clientToken: session.client_token,              // from YOUR backend, for this student only
 *     video: document.querySelector("#camera"),
 *     onResult: (r) => render(r),                     // every processed frame
 *     onFinal: (f) => finished(f),                    // verification / monitoring ended
 *     onError: (e) => console.warn(e),
 *   });
 *   await client.startCamera();                       // asks for webcam permission
 *   client.connect();
 *   ...
 *   client.stop();                                    // exam page closed / exam over
 *
 * Flow control: at most ONE frame is in flight. The next frame is captured only
 * after the server answered the previous one (and never faster than `fps`), so
 * nothing queues up on a slow network or a busy server.
 */
(function (global) {
  "use strict";

  class ExamoraCameraClient {
    constructor(options) {
      this.options = Object.assign({
        fps: 10,               // the server recommends 10 (see SessionCreated.recommended_fps)
        width: 640,            // the AI was tuned for 640x480; larger frames are downscaled
        height: 480,
        jpegQuality: 0.8,      // ~25-40 KB per frame at 640x480
        reconnect: true,       // monitoring: reconnect after a network drop
        maxReconnectAttempts: 10,
        onResult: () => {},
        onFinal: () => {},
        onError: () => {},
        onStatus: () => {},    // "camera-ready" | "connecting" | "connected" | "reconnecting" | "closed"
      }, options);
      if (!this.options.video) throw new Error("options.video (<video> element) is required");
      this.canvas = document.createElement("canvas");
      this.canvas.width = this.options.width;
      this.canvas.height = this.options.height;
      this.context = this.canvas.getContext("2d", { alpha: false });
      this.stream = null;
      this.socket = null;
      this.inFlight = false;
      this.ready = false;
      this.finished = false;
      this.stopped = false;
      this.timer = null;
      this.lastSent = 0;
      this.reconnectAttempts = 0;
      this.stats = { sent: 0, results: 0, errors: 0 };
    }

    /** 1. Ask for webcam permission and show the stream in the page. */
    async startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("This browser cannot access the camera (needs HTTPS or localhost).");
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: this.options.width },
          height: { ideal: this.options.height },
          frameRate: { ideal: 15, max: 30 },
          facingMode: "user",
        },
      });
      const video = this.options.video;
      video.srcObject = this.stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      // If the camera stops (unplugged, permission revoked) the server will log missing frames.
      this.stream.getVideoTracks().forEach((track) => {
        track.addEventListener("ended", () =>
          this.options.onError({ code: "camera_ended", message: "The camera stopped." }));
      });
      this.options.onStatus("camera-ready");
    }

    /** 2. Open the WebSocket, authenticate, then stream frames. */
    connect() {
      if (this.stopped || this.finished) return;
      const url = this.options.aiServerUrl.replace(/\/$/, "") + this.options.websocketPath;
      this.options.onStatus(this.reconnectAttempts ? "reconnecting" : "connecting");
      const socket = new WebSocket(url);
      socket.binaryType = "arraybuffer";
      this.socket = socket;
      this.ready = false;
      this.inFlight = false;

      socket.onopen = () => {
        // The token goes in the first message, never in the URL (URLs end up in logs).
        socket.send(JSON.stringify({ type: "auth", token: this.options.clientToken }));
      };
      socket.onmessage = (event) => this._onMessage(event);
      socket.onerror = () => {};   // onclose follows and handles it
      socket.onclose = (event) => {
        this.ready = false;
        this._stopLoop();
        if (this.finished || this.stopped) {
          this.options.onStatus("closed");
          return;
        }
        if (event.code === 4401 || event.code === 4403 || event.code === 4409) {
          this.options.onError({ code: "connection_refused", closeCode: event.code,
                                 message: "The AI service refused the connection." });
          this.options.onStatus("closed");
          return;
        }
        if (this.options.reconnect && this.reconnectAttempts < this.options.maxReconnectAttempts) {
          this.reconnectAttempts += 1;
          const delay = Math.min(1000 * 2 ** (this.reconnectAttempts - 1), 8000);
          setTimeout(() => this.connect(), delay);
        } else {
          this.options.onError({ code: "connection_lost", message: "Connection to the AI service lost." });
          this.options.onStatus("closed");
        }
      };
    }

    _onMessage(event) {
      if (typeof event.data !== "string") return;
      let message;
      try { message = JSON.parse(event.data); } catch (e) { return; }
      switch (message.type) {
        case "ready":
          this.ready = true;
          this.reconnectAttempts = 0;
          if (message.recommended_fps) this.options.fps = Math.min(this.options.fps, message.recommended_fps);
          this.options.onStatus("connected");
          this._startLoop();
          break;
        case "result":
          this.inFlight = false;
          this.stats.results += 1;
          this.options.onResult(message);
          break;
        case "final":
          this.inFlight = false;
          this.finished = true;
          this._stopLoop();
          this.options.onFinal(message);
          if (this.socket) this.socket.close(1000);
          break;
        case "error":
          this.inFlight = false;
          this.stats.errors += 1;
          this.options.onError(message);
          break;
        default:   // "pong", "status"
          break;
      }
    }

    _startLoop() {
      this._stopLoop();
      const tick = () => {
        this.timer = setTimeout(tick, 1000 / this.options.fps / 2);
        if (!this.ready || this.inFlight) return;
        const now = performance.now();
        if (now - this.lastSent < 1000 / this.options.fps) return;
        this.lastSent = now;
        this._sendFrame();
      };
      tick();
    }

    _stopLoop() {
      if (this.timer) clearTimeout(this.timer);
      this.timer = null;
    }

    /** 3./4. Capture the current video frame (NOT mirrored) and send it as JPEG bytes. */
    _sendFrame() {
      const video = this.options.video;
      const socket = this.socket;
      if (!socket || socket.readyState !== WebSocket.OPEN || video.readyState < 2) return;
      this.inFlight = true;
      const frameId = (this.frameId = (this.frameId || 0) + 1);
      this.context.drawImage(video, 0, 0, this.canvas.width, this.canvas.height);
      this.canvas.toBlob((blob) => {
        if (!blob || socket.readyState !== WebSocket.OPEN) { this.inFlight = false; return; }
        blob.arrayBuffer().then((buffer) => {
          if (socket.readyState === WebSocket.OPEN) {
            socket.send(buffer);
            this.stats.sent += 1;
          } else {
            this.inFlight = false;
          }
        });
      }, "image/jpeg", this.options.jpegQuality);
      // Safety net: never stay blocked if the reply to THIS frame is lost.
      setTimeout(() => { if (this.inFlight && this.frameId === frameId) this.inFlight = false; }, 5000);
    }

    /** 8. Stop everything (the backend ends the AI session with POST /stop-monitoring). */
    stop() {
      this.stopped = true;
      this._stopLoop();
      if (this.socket && this.socket.readyState <= WebSocket.OPEN) this.socket.close(1000);
      if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
      this.options.onStatus("closed");
    }
  }

  global.ExamoraCameraClient = ExamoraCameraClient;
  if (typeof module !== "undefined" && module.exports) module.exports = ExamoraCameraClient;
})(typeof window !== "undefined" ? window : globalThis);
