"""Value types shared by detection, tracking and evaluation.

Image coordinates follow OpenCV: origin at the top-left pixel corner, x to the right,
y down, in pixels. Boxes are ``(x1, y1, x2, y2)`` with ``x1 <= x2`` and ``y1 <= y2``.
"""

from __future__ import annotations

from dataclasses import dataclass

# Class index of "cat" in the 80-class COCO label set used by Ultralytics models.
COCO_CAT_CLASS_ID = 15


@dataclass(frozen=True, slots=True)
class Detection:
    """One detected object in one image."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = COCO_CAT_CLASS_ID
    label: str = "cat"
    # Set by a tracker: the same id across frames means the same object.
    track_id: int | None = None

    def __post_init__(self) -> None:
        if not (self.x1 <= self.x2 and self.y1 <= self.y2):
            raise ValueError(f"box corners out of order: {self.xyxy}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))
