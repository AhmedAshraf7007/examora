"""
preview.py
==========
Draws the webcam preview window: a mirrored "selfie" view with face boxes,
status lines and the head-turn challenge prompt. Drawing only - the AI always
works on the raw, non-mirrored frame.
"""

from typing import List, Optional, Tuple

import cv2

from .detection import FrameAnalysis
from .monitor import ALERT, INFO, MUTED, OK, WARN

GREEN = (60, 200, 60)
RED = (50, 50, 230)
ORANGE = (0, 150, 255)
YELLOW = (0, 220, 255)
BLUE = (255, 170, 0)
WHITE = (255, 255, 255)
GRAY = (190, 190, 190)

LEVEL_COLOURS = {OK: GREEN, INFO: BLUE, WARN: YELLOW, ALERT: RED, MUTED: WHITE}


def draw_text(img, text: str, x: int, y: int, color, max_width: int,
              scale: float = 0.65, thickness: int = 2) -> None:
    """Readable text with a dark outline; the font shrinks if the text is too wide."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    while scale > 0.3:
        (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if text_w <= max_width:
            break
        scale -= 0.05
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_prompt(display, text: str, direction: Optional[str]) -> None:
    height, width = display.shape[:2]
    y = height - 70
    overlay = display.copy()
    cv2.rectangle(overlay, (0, y - 40), (width, y + 30), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
    draw_text(display, text, 20, y, YELLOW, width - 40, 0.9, 2)
    if direction:
        # The preview is mirrored, so the student's LEFT is the left of the screen.
        cx, cy = width // 2, height // 2
        dx = -width // 4 if direction == "LEFT" else width // 4
        cv2.arrowedLine(display, (cx, cy), (cx + dx, cy), (0, 0, 0), 14, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(display, (cx, cy), (cx + dx, cy), YELLOW, 8, cv2.LINE_AA, tipLength=0.3)


def _draw_alerts(display, alerts: List[str]) -> None:
    """Red warning banner under the status lines (phone / gaze incidents)."""
    width = display.shape[1]
    top = 96
    for text in alerts[:2]:
        cv2.rectangle(display, (0, top), (width, top + 30), RED, -1)
        draw_text(display, text, 10, top + 21, WHITE, width - 20, 0.6, 2)
        top += 34


def render(frame, analysis: FrameAnalysis, lines: List[Tuple[str, str]],
           prompt: Optional[Tuple[str, Optional[str]]] = None,
           debug_text: Optional[str] = None, alerts: Optional[List[str]] = None):
    display = cv2.flip(frame, 1)                  # mirrored preview ONLY
    height, width = display.shape[:2]

    box_color = GREEN if analysis.face_count == 1 else RED
    for face in analysis.faces:
        x, y, w, h = face.box
        mirrored_x = width - (x + w)
        cv2.rectangle(display, (mirrored_x, y), (mirrored_x + w, y + h), box_color, 2)
        if debug_text is not None and face.landmarks is not None:
            for (lx, ly) in face.landmarks:
                cv2.circle(display, (int(width - lx), int(ly)), 2, YELLOW, -1)

    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (width, 92), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)
    max_w = width - 20
    for i, (text, level) in enumerate(lines[:3]):
        scale, thickness = (0.55, 1) if i == 2 else (0.65, 2)
        draw_text(display, text, 10, 28 + 27 * i, LEVEL_COLOURS.get(level, WHITE),
                  max_w, scale, thickness)

    if alerts:
        _draw_alerts(display, alerts)
    if prompt is not None:
        _draw_prompt(display, *prompt)
    if debug_text:
        draw_text(display, debug_text, 10, height - 34, GRAY, max_w, 0.45, 1)
    draw_text(display, "Q: quit | D: debug | R: proctor retry (when blocked)",
              10, height - 12, WHITE, max_w, 0.45, 1)
    return display
