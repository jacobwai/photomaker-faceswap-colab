"""Visible AI-generated frame labelling helper for video output."""

from __future__ import annotations

import cv2
import numpy as np


def label_frame(
    frame: np.ndarray,
    text: str = "AI GENERATED",
    *,
    visible: bool = True,
) -> np.ndarray:
    """Return a copy of frame; if visible is True, draw a subtle AI-generated badge."""
    if frame is None or frame.size == 0:
        return frame
    out = frame.copy()
    if not visible:
        return out
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(w, h) / 1400.0)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x = 8
    pad_y = 6
    x1 = 10
    y1 = max(10, h - th - baseline - pad_y * 2 - 10)
    x2 = min(w - 10, x1 + tw + pad_x * 2)
    y2 = min(h - 10, y1 + th + baseline + pad_y * 2)
    cv2.rectangle(out, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.putText(
        out,
        text,
        (x1 + pad_x, y2 - baseline - pad_y),
        font,
        scale,
        (240, 240, 240),
        thickness,
        cv2.LINE_AA,
    )
    return out