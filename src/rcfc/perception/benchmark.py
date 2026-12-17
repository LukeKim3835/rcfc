"""Run a detector over an evaluation set and collect accuracy and latency."""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rcfc.perception.datasets import EvalSet
from rcfc.perception.evaluation import (
    DetectionEvaluation,
    LatencyStats,
    OperatingPoint,
    match_image,
)
from rcfc.perception.types import Detection

# Predictions are kept down to this confidence so that one pass gives the whole
# precision/recall curve; operating points are then read off at any threshold.
LOW_CONFIDENCE = 0.01


@dataclass
class BenchmarkResult:
    evaluation: DetectionEvaluation
    tags: tuple[str, ...]
    latency_ms: list[float]
    inference_ms: list[float]

    def subset(self, tag: str) -> DetectionEvaluation:
        return DetectionEvaluation(
            tuple(r for r, t in zip(self.evaluation.images, self.tags, strict=True) if t == tag)
        )

    def summary(self, threshold: float) -> dict[str, Any]:
        op = self.evaluation.at(threshold)
        best = self.evaluation.best_f1()
        out: dict[str, Any] = {
            "images": len(self.tags),
            "cat_boxes": self.evaluation.num_gt,
            "ap50": self.evaluation.average_precision(),
            "at_threshold": _op_dict(op),
            "best_f1": _op_dict(best),
            "false_alarm_rate_by_tag": {
                tag: self.subset(tag).at(threshold).image_false_alarm_rate
                for tag in ("hard_negative", "negative")
                if tag in self.tags
            },
            "latency_ms": asdict(LatencyStats.from_samples(self.latency_ms)),
        }
        if self.inference_ms:
            out["inference_ms"] = asdict(LatencyStats.from_samples(self.inference_ms))
        return out


def _op_dict(op: OperatingPoint) -> dict[str, Any]:
    d = asdict(op)
    d["image_recall"] = op.image_recall
    d["image_false_alarm_rate"] = op.image_false_alarm_rate
    return d


def run_benchmark(
    evalset: EvalSet,
    detect: Callable[[np.ndarray], list[Detection]],
    *,
    read_image: Callable[[Path], np.ndarray],
    timing: Callable[[], tuple[float, float | None]],
    warmup: int = 5,
    iou_threshold: float = 0.5,
    progress: Callable[[int, int], None] | None = None,
) -> BenchmarkResult:
    """Detect every image once. ``timing()`` returns (total_ms, inference_ms) of the last
    call; the first ``warmup`` calls (on the first image) are not timed."""
    if not evalset.images:
        raise ValueError("empty evaluation set")
    first = read_image(evalset.root / evalset.images[0].file)
    for _ in range(warmup):
        detect(first)

    results, tags, latency, inference = [], [], [], []
    for n, img in enumerate(evalset.images):
        frame = read_image(evalset.root / img.file)
        h, w = frame.shape[:2]
        preds = detect(frame)
        total_ms, infer_ms = timing()
        latency.append(total_ms)
        if infer_ms is not None:
            inference.append(infer_ms)
        gt, ignore = img.boxes_px(evalset.box_units, w, h)
        results.append(match_image(preds, gt, ignore, iou_threshold))
        tags.append(img.tag)
        if progress:
            progress(n + 1, len(evalset.images))
    return BenchmarkResult(DetectionEvaluation(tuple(results)), tuple(tags), latency, inference)


def environment() -> dict[str, str]:
    """Where a benchmark ran; latency numbers mean nothing without it."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    info["cpu"] = platform.processor() or platform.machine()
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        info["torch_threads"] = str(torch.get_num_threads())
    except ImportError:
        pass
    return info


def write_report(path: Path, data: dict[str, Any]) -> None:
    def clean(x: Any) -> Any:
        if isinstance(x, float) and math.isnan(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list | tuple):
            return [clean(v) for v in x]
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2) + "\n", encoding="utf-8")
