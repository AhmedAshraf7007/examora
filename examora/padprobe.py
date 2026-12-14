"""
padprobe.py
===========
Records the RAW passive-PAD outputs for whatever is in front of the webcam, so
the model can be evaluated honestly on your own camera:

    python -m examora.padprobe --label live   --seconds 15   (your real face)
    python -m examora.padprobe --label phone  --seconds 15   (photo on a phone screen)
    python -m examora.padprobe --label print  --seconds 15   (printed photo)

Each scored frame is appended to logs/pad_probe.csv with both networks' 3-class
softmax outputs. At the end a summary shows how many frames would pass the
configured LIVE threshold. Nothing else is logged and no exam is started.
Press Q to stop early. No images are saved.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2

from .camera import Camera
from .config import DEFAULT_SETTINGS, PROJECT_ROOT
from .detection import FaceDetector
from .liveness import PassiveLivenessChecker
from .preview import GREEN, RED, WHITE, YELLOW, draw_text

FIELDS = ["timestamp", "label", "live_probability", "face_width", "v2_class0", "v2_class1",
          "v2_class2", "v1se_class0", "v1se_class1", "v1se_class2"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record raw passive-PAD outputs")
    parser.add_argument("--label", required=True, help="what is shown: live, phone, print, ...")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "logs" / "pad_probe.csv"))
    parser.add_argument("--no-window", action="store_true", help="do not open a preview window")
    args = parser.parse_args(argv)
    settings = DEFAULT_SETTINGS

    detector = FaceDetector(settings)
    pad = PassiveLivenessChecker(settings)
    if not pad.load():
        print(f"[ERROR] passive PAD unavailable: {pad.error}")
        return 1
    camera = Camera(settings)
    if not camera.open():
        print(f"[ERROR] webcam index {settings.camera_index} could not be opened")
        return 3

    rows, frames_seen, frames_with_face = [], 0, 0
    deadline = time.monotonic() + args.seconds
    last = 0.0
    try:
        while time.monotonic() < deadline:
            ok, frame = camera.read()
            if not ok:
                if camera.failed:
                    print("[ERROR] webcam stopped delivering frames")
                    break
                continue
            frames_seen += 1
            analysis = detector.analyze(frame)
            face = analysis.primary
            prob = None
            if face is not None:
                frames_with_face += 1
                if time.monotonic() - last >= 0.2:
                    last = time.monotonic()
                    raw = pad.raw_scores(frame, face.box)
                    prob = pad.live_probability(frame, face.box)
                    v2 = raw["MiniFASNetV2"] if raw else [None] * 3
                    v1 = raw["MiniFASNetV1SE"] if raw else [None] * 3
                    rows.append([datetime.now().isoformat(timespec="seconds"), args.label,
                                 f"{prob:.4f}", face.box[2], *v2, *v1])
            if not args.no_window:
                display = cv2.flip(frame, 1)
                width = display.shape[1]
                text = (f"{args.label}: faces={analysis.face_count} scored={len(rows)} "
                        f"last live p={rows[-1][2] if rows else 'n/a'}")
                colour = WHITE if prob is None else (
                    GREEN if prob >= settings.pad_live_threshold else
                    RED if prob <= settings.pad_spoof_threshold else YELLOW)
                draw_text(display, text, 10, 28, colour, width - 20, 0.6, 1)
                draw_text(display, "PAD probe - press Q to stop", 10, display.shape[0] - 12,
                          WHITE, width - 20, 0.5, 1)
                cv2.imshow("Examora PAD probe", display)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
    finally:
        camera.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    if rows:
        new_file = not os.path.exists(args.output)
        with open(args.output, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(FIELDS)
            writer.writerows(rows)
    probs = [float(r[2]) for r in rows]
    print(f"label={args.label} frames={frames_seen} with_one_face={frames_with_face} "
          f"scored={len(probs)}")
    if probs:
        passing = sum(p >= settings.pad_live_threshold for p in probs)
        print(f"live probability min={min(probs):.4f} mean={sum(probs) / len(probs):.4f} "
              f"max={max(probs):.4f}; frames >= LIVE threshold {settings.pad_live_threshold:.2f}: "
              f"{passing}/{len(probs)}")
        print(f"rows appended to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
