"""Frame sources: a webcam, a video file, or still images, behind one iterator.

OpenCV (the ``vision`` or ``detect`` extra) is imported lazily. Frames are BGR uint8
arrays, as OpenCV delivers them.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    image: np.ndarray
    # Seconds: wall-clock capture time for cameras, media time for video and images.
    timestamp_s: float
    name: str = ""


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("camera and video input need OpenCV: uv sync --extra vision") from exc
    return cv2


class FrameSource:
    """Iterate over frames; use as a context manager so the device is released."""

    def __init__(self, description: str) -> None:
        self.description = description

    def __iter__(self) -> Iterator[Frame]:
        raise NotImplementedError

    def close(self) -> None:
        """Release the device or file (idempotent)."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class CaptureSource(FrameSource):
    """A webcam index or a video file, read with ``cv2.VideoCapture``."""

    def __init__(self, target: int | str, *, width: int | None = None, height: int | None = None):
        cv2 = _cv2()
        self._live = isinstance(target, int)
        if self._live and sys.platform == "win32":
            # DirectShow opens most USB webcams much faster than the default MSMF backend.
            self._cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(target)
        if not self._cap.isOpened():
            kind = "camera" if self._live else "video file"
            raise RuntimeError(f"could not open {kind} {target!r}")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 0 else None
        super().__init__(f"camera {target}" if self._live else str(target))

    def __iter__(self) -> Iterator[Frame]:
        index = 0
        start = time.monotonic()
        while self._cap is not None:
            ok, image = self._cap.read()
            if not ok:
                return
            if self._live:
                stamp = time.monotonic() - start
            else:
                stamp = index / self.fps if self.fps else float(index)
            yield Frame(index, image, stamp)
            index += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ImageSource(FrameSource):
    """One image file, or every image in a folder (sorted by name)."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        if path.is_dir():
            self.paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file():
            self.paths = [path]
        else:
            raise RuntimeError(f"no such image or folder: {path}")
        if not self.paths:
            raise RuntimeError(f"no images ({', '.join(sorted(IMAGE_SUFFIXES))}) in {path}")
        super().__init__(str(path))

    def __iter__(self) -> Iterator[Frame]:
        cv2 = _cv2()
        for index, path in enumerate(self.paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"could not read image {path}")
            yield Frame(index, image, float(index), name=path.name)


def open_source(
    *,
    webcam: int | None = None,
    video: str | Path | None = None,
    image: str | Path | None = None,
    width: int | None = None,
    height: int | None = None,
) -> FrameSource:
    """Open exactly one of a webcam index, a video file or an image file/folder."""
    given = [x is not None for x in (webcam, video, image)]
    if sum(given) != 1:
        raise ValueError("give exactly one of webcam, video, image")
    if webcam is not None:
        return CaptureSource(webcam, width=width, height=height)
    if video is not None:
        if not Path(video).is_file():
            raise RuntimeError(f"no such video file: {video}")
        return CaptureSource(str(video))
    assert image is not None
    return ImageSource(image)
