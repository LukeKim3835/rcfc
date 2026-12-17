"""Cat detection with a pretrained Ultralytics YOLO model (COCO ``cat`` class).

No training: the model is used as published. Ultralytics and PyTorch are imported only
when a ``YoloCatDetector`` is built, so the rest of ``rcfc`` works without the
``detect`` extra. The model object can be injected, which keeps the tests free of
downloads and GPUs.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from rcfc.config import PerceptionConfig
from rcfc.log import get_logger
from rcfc.perception.types import COCO_CAT_CLASS_ID, Detection

log = get_logger(__name__)


class Detector(Protocol):
    """Anything that turns a BGR image (H x W x 3, uint8) into detections."""

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


@dataclass(frozen=True, slots=True)
class Timing:
    """Latency of one call, in milliseconds. ``total`` is wall time around the call."""

    total_ms: float
    preprocess_ms: float | None = None
    inference_ms: float | None = None
    postprocess_ms: float | None = None


def detections_from_arrays(
    xyxy: np.ndarray,
    confidences: np.ndarray,
    class_ids: np.ndarray,
    names: dict[int, str] | Sequence[str],
    track_ids: np.ndarray | None = None,
    *,
    min_confidence: float = 0.0,
    keep_classes: Sequence[int] = (COCO_CAT_CLASS_ID,),
) -> list[Detection]:
    """Convert model output arrays to ``Detection`` objects, highest confidence first."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=float).reshape(-1)
    class_ids = np.asarray(class_ids).astype(int).reshape(-1)
    if not len(xyxy) == len(confidences) == len(class_ids):
        raise ValueError("xyxy, confidences and class_ids must have the same length")
    ids = None if track_ids is None else np.asarray(track_ids).astype(int).reshape(-1)
    out = []
    for i in range(len(xyxy)):
        cls = int(class_ids[i])
        conf = float(np.clip(confidences[i], 0.0, 1.0))
        if cls not in keep_classes or conf < min_confidence:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        out.append(
            Detection(
                x1=min(x1, x2),
                y1=min(y1, y2),
                x2=max(x1, x2),
                y2=max(y1, y2),
                confidence=conf,
                class_id=cls,
                label=str(names[cls]),
                track_id=None if ids is None else int(ids[i]),
            )
        )
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out


def resolve_device(device: str) -> str:
    """Map ``"auto"`` to ``"cuda:0"`` when PyTorch sees a GPU, else ``"cpu"``."""
    if device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def resolve_model_path(model: str, model_dir: Path) -> str:
    """A bare official name such as ``yolo26n.pt`` lives in ``model_dir``; paths stay."""
    path = Path(model)
    if path.parent == Path(".") and not path.exists():
        return str(model_dir / path.name)
    return str(path)


@dataclass
class YoloCatDetector:
    """Pretrained YOLO restricted to the COCO cat class.

    ``detect`` runs one image independently; ``track`` keeps ByteTrack state between
    calls so that the same cat keeps its ``track_id`` (call ``reset_tracker`` when the
    video source changes).
    """

    config: PerceptionConfig = field(default_factory=PerceptionConfig)
    model: Any = None  # an ultralytics.YOLO; built from config when None
    tracker: str = "bytetrack.yaml"
    last_timing: Timing | None = field(default=None, init=False)
    _device: str = field(default="cpu", init=False)

    def __post_init__(self) -> None:
        if self.model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise RuntimeError(
                    "cat detection needs the 'detect' extra: uv sync --extra detect"
                ) from exc
            path = resolve_model_path(self.config.model, self.config.model_dir)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.model = YOLO(path)  # downloads official weights on first use
            self._device = resolve_device(self.config.device)
            log.info(
                "detector ready",
                extra={"data": {"model": path, "device": self._device}},
            )
        else:
            self._device = self.config.device if self.config.device != "auto" else "cpu"

    @property
    def device(self) -> str:
        return self._device

    def _kwargs(self, confidence: float | None) -> dict[str, Any]:
        return {
            "classes": [COCO_CAT_CLASS_ID],
            "conf": self.config.confidence_threshold if confidence is None else confidence,
            "imgsz": self.config.image_size,
            "device": self._device,
            "verbose": False,
        }

    def _convert(self, result: Any, start: float, min_conf: float) -> list[Detection]:
        boxes = result.boxes
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = _to_numpy(boxes.id)
        dets = detections_from_arrays(
            _to_numpy(boxes.xyxy),
            _to_numpy(boxes.conf),
            _to_numpy(boxes.cls),
            result.names,
            ids,
            min_confidence=min_conf,
        )
        speed = getattr(result, "speed", None) or {}
        self.last_timing = Timing(
            total_ms=(time.perf_counter() - start) * 1e3,
            preprocess_ms=speed.get("preprocess"),
            inference_ms=speed.get("inference"),
            postprocess_ms=speed.get("postprocess"),
        )
        return dets

    def detect(self, frame: np.ndarray, confidence: float | None = None) -> list[Detection]:
        """Cats in one BGR image; ``confidence`` overrides the configured threshold."""
        kwargs = self._kwargs(confidence)
        start = time.perf_counter()
        result = self.model.predict(frame, **kwargs)[0]
        return self._convert(result, start, kwargs["conf"])

    def track(self, frame: np.ndarray, confidence: float | None = None) -> list[Detection]:
        """Like ``detect`` but with persistent ByteTrack ids (``Detection.track_id``)."""
        kwargs = self._kwargs(confidence)
        start = time.perf_counter()
        result = self.model.track(frame, persist=True, tracker=self.tracker, **kwargs)[0]
        return self._convert(result, start, kwargs["conf"])

    def reset_tracker(self) -> None:
        """Forget all tracks (new video, or the camera jumped)."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            tracker.reset()


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)
