"""Cat detectors for the app, behind one call: ``detect(frame) -> list[Detection]``.

* ``SimulatedCatDetector``: for the simulated wrist camera. It projects the cat
  stand-in's true box through the camera model and degrades it like the 3A detector
  (misses, box noise, rare false positives; ``rcfc.sim.servo_sim.simulated_detections``).
  It reads ``frame.truth``, so it only works on simulated frames.
* ``YoloFrameDetector``: the real pretrained YOLO detector from 3A (``detect`` extra),
  loaded on first use, for real camera frames.
"""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from rcfc.app.camera import CameraFrame
from rcfc.config import PerceptionConfig
from rcfc.perception.servo import CameraIntrinsics
from rcfc.perception.types import Detection
from rcfc.sim.servo_sim import DetectorModel, simulated_detections


class FrameDetector(Protocol):
    name: str

    def detect(self, frame: CameraFrame) -> list[Detection]: ...


class SimulatedCatDetector:
    name = "simulated"

    def __init__(
        self,
        intrinsics: CameraIntrinsics | None = None,
        model: DetectorModel | None = None,
        seed: int = 0,
    ) -> None:
        self.intrinsics = intrinsics or CameraIntrinsics()
        # Latency is real here (the job runs detection on the newest frame), so the
        # model's own delay is not used.
        self.model = model or DetectorModel(latency_s=0.0, latency_jitter_s=0.0)
        self._rng = np.random.default_rng(seed)

    def detect(self, frame: CameraFrame) -> list[Detection]:
        if frame.truth is None or frame.joints_rad is None:
            raise ValueError("the simulated detector needs simulated frames (truth, joints)")
        return simulated_detections(
            frame.joints_rad[:3],
            frame.truth["cat_xy"],
            frame.truth["cat_heading"],
            self.intrinsics,
            self.model,
            self._rng,
        )


class YoloFrameDetector:
    name = "yolo"

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self._detector = None
        self._lock = threading.Lock()

    def detect(self, frame: CameraFrame) -> list[Detection]:
        with self._lock:
            if self._detector is None:
                from rcfc.perception.detector import YoloCatDetector

                self._detector = YoloCatDetector(self.config)  # type: ignore[assignment]
            return self._detector.detect(frame.image)  # type: ignore[attr-defined]
