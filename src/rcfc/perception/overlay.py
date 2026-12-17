"""Drawing detections on frames for the live view and saved videos (OpenCV)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rcfc.perception.types import Detection

_GREEN = (80, 200, 60)  # BGR
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)


def draw_detections(
    image: np.ndarray, detections: Sequence[Detection], status: str | None = None
) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels and an optional status line."""
    import cv2

    out = image.copy()
    for det in detections:
        p1 = (round(det.x1), round(det.y1))
        p2 = (round(det.x2), round(det.y2))
        cv2.rectangle(out, p1, p2, _GREEN, 2)
        name = det.label if det.track_id is None else f"{det.label} #{det.track_id}"
        text = f"{name} {det.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(p1[1], th + base + 2)
        cv2.rectangle(out, (p1[0], y - th - base - 2), (p1[0] + tw + 4, y), _GREEN, -1)
        cv2.putText(out, text, (p1[0] + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _BLACK, 1)
        cx, cy = det.center
        cv2.drawMarker(out, (round(cx), round(cy)), _GREEN, cv2.MARKER_CROSS, 12, 2)
    if status:
        cv2.putText(out, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _BLACK, 3)
        cv2.putText(out, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _WHITE, 1)
    return out
