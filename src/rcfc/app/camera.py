"""Cameras for the app: a background thread grabs frames, the newest one is kept.

Every camera exposes the same small interface (``latest``, ``wait_newer``, ``jpeg``), so
the live view, photo capture and Find My Cat don't care whether frames come from the
simulated wrist camera, a webcam or (here) a synthetic test pattern.

JPEG encoding uses OpenCV (``vision`` extra), imported lazily. A frame is encoded at most
once, however many phones watch the stream.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rcfc.log import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class CameraFrame:
    index: int
    image: np.ndarray  # BGR uint8, H x W x 3
    timestamp_s: float  # time.monotonic() at capture
    # Arm joint positions at capture (cameras on the arm); used to aim at what was seen.
    joints_rad: tuple[float, ...] | None = None
    # Simulation only: ground truth for the simulated detector (never used for control).
    truth: dict[str, Any] | None = field(default=None, compare=False)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


def encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("JPEG encoding needs OpenCV: uv sync --extra vision") from exc
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class Camera:
    """Base class: subclasses implement ``_grab`` (and optionally ``_open``/``_release``).

    ``name``: short id stored with photos. ``simulated``: images are renders.
    ``on_arm``: the camera moves with the arm (Find My Cat can aim it).
    """

    name = "camera"
    simulated = False
    on_arm = False

    def __init__(self, fps: float = 15.0, jpeg_quality: int = 80) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self._cond = threading.Condition()
        self._latest: CameraFrame | None = None
        self._jpeg_cache: tuple[int, bytes] | None = None
        self._jpeg_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._index = 0
        self.error: str | None = None
        self.measured_fps = 0.0

    # -- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"camera-{self.name}", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._release()

    # -- frames ----------------------------------------------------------------------------

    def latest(self) -> CameraFrame | None:
        with self._cond:
            return self._latest

    def wait_newer(self, after_index: int, timeout_s: float) -> CameraFrame | None:
        """The newest frame with ``index > after_index``, waiting up to ``timeout_s``."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._latest is None or self._latest.index <= after_index:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    return None
                self._cond.wait(remaining)
            return self._latest

    def jpeg(self, frame: CameraFrame) -> bytes:
        with self._jpeg_lock:
            if self._jpeg_cache is not None and self._jpeg_cache[0] == frame.index:
                return self._jpeg_cache[1]
            data = encode_jpeg(frame.image, self.jpeg_quality)
            self._jpeg_cache = (frame.index, data)
            return data

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "simulated": self.simulated,
            "on_arm": self.on_arm,
            "fps": round(self.measured_fps, 1),
            "error": self.error,
        }

    # -- subclass hooks --------------------------------------------------------------------

    def _open(self) -> None:
        """Acquire the device (called in ``start``, before the thread runs)."""

    def _release(self) -> None:
        """Release the device (called in ``close``)."""

    def _grab(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Return ``(image, extras)`` or None if no frame is available right now.

        ``extras`` may set ``joints_rad`` and ``truth`` of the ``CameraFrame``."""
        raise NotImplementedError

    # -- internals -------------------------------------------------------------------------

    def _loop(self) -> None:
        period = 1.0 / self.fps
        next_t = time.monotonic()
        window: list[float] = []
        while self._running:
            try:
                grabbed = self._grab()
                self.error = None
            except Exception as exc:  # keep the server alive; report via status
                if self.error != str(exc):
                    log.exception("camera grab failed")
                self.error = str(exc)
                grabbed = None
            now = time.monotonic()
            if grabbed is not None:
                image, extras = grabbed
                self._index += 1
                frame = CameraFrame(self._index, image, now, **extras)
                with self._cond:
                    self._latest = frame
                    self._cond.notify_all()
                window = [t for t in (*window, now) if now - t <= 2.0]
                self.measured_fps = (
                    (len(window) - 1) / (window[-1] - window[0]) if len(window) > 1 else 0.0
                )
            next_t += period
            delay = next_t - time.monotonic()
            if delay < -period:  # fell behind (slow grab): don't try to catch up
                next_t = time.monotonic()
                delay = 0.0
            time.sleep(max(delay, 0.001))
        try:
            self._thread_exit()
        except Exception:
            log.exception("camera cleanup failed")
        with self._cond:
            self._cond.notify_all()

    def _thread_exit(self) -> None:
        """Clean-up that must run in the camera thread (e.g. an OpenGL context)."""


class SyntheticCamera(Camera):
    """A moving test pattern (numpy only). For tests and for running the app without a
    camera or MuJoCo: ``rcfc serve --camera test``."""

    name = "test-pattern"
    simulated = True

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: float = 15.0,
        jpeg_quality: int = 80,
        joints: Callable[[], tuple[float, ...] | None] | None = None,
    ) -> None:
        super().__init__(fps, jpeg_quality)
        self.width, self.height = width, height
        self._joints = joints
        yy, xx = np.mgrid[0:height, 0:width]
        self._base = np.stack(
            [(xx * 255 // max(width - 1, 1)), (yy * 255 // max(height - 1, 1)), xx * 0 + 96],
            axis=-1,
        ).astype(np.uint8)

    def _grab(self) -> tuple[np.ndarray, dict[str, Any]]:
        img = self._base.copy()
        # A bright bar that sweeps across, so a frozen stream is easy to spot.
        x = int((time.monotonic() * 120) % self.width)
        img[:, max(x - 8, 0) : x + 8] = 255
        extras: dict[str, Any] = {}
        if self._joints is not None:
            extras["joints_rad"] = self._joints()
        return img, extras
