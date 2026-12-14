"""
fetch_models.py
===============
Downloads / prepares the two behaviour-monitoring models into `models/`:

  models/face_landmarker.task   MediaPipe Face Landmarker (eye tracking), ~3.7 MB,
                                downloaded directly from Google's model storage.
  models/yolo11n_480x640.onnx   YOLO11n COCO detector (phone detection, default), ~10 MB
  models/yolo11s_480x640.onnx   YOLO11s (more accurate, ~3x slower; optional), ~38 MB
                                480x640 = the webcam's own shape (no padding).
                                Ultralytics publishes PyTorch weights only, so the
                                ONNX files are EXPORTED once with the `ultralytics`
                                package. That package (and PyTorch) is needed only
                                for this one step, never at exam time - install it
                                in a separate throw-away venv, see README.md.

Run:  python -m examora.fetch_models              (skips files that already exist)
      python -m examora.fetch_models --export-with C:\\path\\to\\export-venv\\Scripts\\python.exe
"""

import argparse
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from .config import DEFAULT_SETTINGS

FACE_LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                       "face_landmarker/float16/1/face_landmarker.task")

_EXPORT_SCRIPT = """
import shutil, sys
from ultralytics import YOLO
target, weights, height, width = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
path = YOLO(weights).export(format="onnx", imgsz=[height, width], opset=17, simplify=True)
shutil.copy(path, target)
"""
YOLO_VARIANTS = ("yolo11n", "yolo11s")


def _variant_path(name: str) -> Path:
    h, w = DEFAULT_SETTINGS.frame_height, DEFAULT_SETTINGS.frame_width
    return DEFAULT_SETTINGS.phone_model.with_name(f"{name}_{h}x{w}.onnx")


def fetch_face_landmarker(target: Path) -> bool:
    if target.is_file():
        print(f"[OK]   {target.name} already present")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[....] downloading {FACE_LANDMARKER_URL}")
    try:
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, partial)
        partial.replace(target)
    except OSError as exc:
        print(f"[FAIL] download failed: {exc}")
        return False
    print(f"[OK]   saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return True


def export_yolo(target: Path, python: str, weights: str) -> bool:
    if target.is_file():
        print(f"[OK]   {target.name} already present")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[....] exporting {weights} to ONNX with {python}")
    h, w = DEFAULT_SETTINGS.frame_height, DEFAULT_SETTINGS.frame_width
    with tempfile.TemporaryDirectory(prefix="examora-yolo-") as work:
        script = Path(work) / "export.py"
        script.write_text(_EXPORT_SCRIPT, encoding="utf-8")
        completed = subprocess.run([python, str(script), str(target), f"{weights}.pt",
                                    str(h), str(w)], cwd=work)
    if completed.returncode != 0 or not target.is_file():
        print("[FAIL] export failed. Install the exporter first, in a SEPARATE venv:\n"
              "         python -m venv yolo-export\n"
              "         yolo-export\\Scripts\\python -m pip install torch --index-url "
              "https://download.pytorch.org/whl/cpu\n"
              "         yolo-export\\Scripts\\python -m pip install ultralytics onnx onnxslim\n"
              "       then: python -m examora.fetch_models --export-with "
              "yolo-export\\Scripts\\python.exe")
        return False
    print(f"[OK]   saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the behaviour-monitoring models")
    parser.add_argument("--export-with", default=sys.executable,
                        help="python interpreter that has `ultralytics` installed")
    parser.add_argument("--variants", nargs="+", choices=YOLO_VARIANTS, default=list(YOLO_VARIANTS),
                        help="YOLO sizes to export (default: both)")
    args = parser.parse_args(argv)
    ok = fetch_face_landmarker(DEFAULT_SETTINGS.gaze_model)
    for name in args.variants:
        ok &= export_yolo(_variant_path(name), args.export_with, name)
    if not DEFAULT_SETTINGS.phone_model.is_file():
        print(f"[WARN] configured phone_model {DEFAULT_SETTINGS.phone_model.name} is missing")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
