"""Detection metrics: precision, recall, F1, AP@0.5, image-level rates and latency.

A prediction is a true positive when it overlaps a not-yet-matched ground-truth box with
IoU >= ``iou_threshold`` (0.5, as in PASCAL VOC / COCO AP50); predictions are matched
greedily from the highest confidence down. "Ignore" regions (COCO crowd boxes, Open
Images group-of and depiction boxes) neither need to be found nor count as false
positives when a prediction lands on them.

Image-level rates answer the robot's question "is there a cat in view?": an image with
a cat counts as found when at least one prediction is a true positive; an image without
one counts as a false alarm when any prediction remains after ignore regions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from rcfc.perception.types import Detection


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of boxes ``a`` (N x 4) and ``b`` (M x 4), xyxy; returns N x M."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    inter = _intersection(a, b)
    area_a = _area(a)[:, None]
    area_b = _area(b)[None, :]
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def _area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


@dataclass(frozen=True, slots=True)
class ImageResult:
    """Matching outcome of one image, independent of any confidence threshold."""

    scores: np.ndarray  # confidence of each counted (non-ignored) prediction
    is_tp: np.ndarray  # bool, same length as scores
    num_gt: int


def match_image(
    predictions: Sequence[Detection],
    gt_boxes: np.ndarray,
    ignore_boxes: np.ndarray | None = None,
    iou_threshold: float = 0.5,
) -> ImageResult:
    """Greedy matching of one image's predictions to its ground truth."""
    preds = sorted(predictions, key=lambda d: d.confidence, reverse=True)
    gt = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    ignore = np.zeros((0, 4)) if ignore_boxes is None else np.asarray(ignore_boxes, float)
    ignore = ignore.reshape(-1, 4)
    if not preds:
        return ImageResult(np.zeros(0), np.zeros(0, dtype=bool), len(gt))

    boxes = np.array([d.xyxy for d in preds], dtype=float)
    ious = iou_matrix(boxes, gt)
    if len(ignore):
        # A prediction "on" an ignore region: IoU above threshold, or mostly inside it.
        ign_iou = iou_matrix(boxes, ignore).max(axis=1)
        inside = (_intersection(boxes, ignore) / np.maximum(_area(boxes), 1e-9)[:, None]).max(
            axis=1
        )
        on_ignore = (ign_iou >= iou_threshold) | (inside >= 0.5)
    else:
        on_ignore = np.zeros(len(preds), dtype=bool)

    taken = np.zeros(len(gt), dtype=bool)
    scores, tps = [], []
    for i, det in enumerate(preds):
        best_j, best_iou = -1, iou_threshold
        for j in range(len(gt)):
            if not taken[j] and ious[i, j] >= best_iou:
                best_j, best_iou = j, ious[i, j]
        if best_j >= 0:
            taken[best_j] = True
            scores.append(det.confidence)
            tps.append(True)
        elif not on_ignore[i]:
            scores.append(det.confidence)
            tps.append(False)
    return ImageResult(np.array(scores, dtype=float), np.array(tps, dtype=bool), len(gt))


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    # Image level (see module docstring).
    images_with_cat: int
    images_with_cat_found: int
    images_without_cat: int
    images_without_cat_false_alarm: int

    @property
    def image_recall(self) -> float:
        return _ratio(self.images_with_cat_found, self.images_with_cat)

    @property
    def image_false_alarm_rate(self) -> float:
        return _ratio(self.images_without_cat_false_alarm, self.images_without_cat)


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


@dataclass(frozen=True)
class DetectionEvaluation:
    """All images of a dataset, evaluated once at the lowest confidence."""

    images: tuple[ImageResult, ...]

    @property
    def num_gt(self) -> int:
        return sum(r.num_gt for r in self.images)

    def at(self, threshold: float) -> OperatingPoint:
        """Counts and rates when predictions below ``threshold`` are dropped."""
        tp = fp = 0
        with_cat = found = without = alarms = 0
        for r in self.images:
            keep = r.scores >= threshold
            n_tp = int(np.count_nonzero(r.is_tp & keep))
            n_fp = int(np.count_nonzero(~r.is_tp & keep))
            tp += n_tp
            fp += n_fp
            if r.num_gt:
                with_cat += 1
                found += n_tp > 0
            else:
                without += 1
                alarms += n_fp > 0
        fn = self.num_gt - tp
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, self.num_gt)
        f1 = _ratio(2 * tp, 2 * tp + fp + fn)
        return OperatingPoint(
            threshold, tp, fp, fn, precision, recall, f1, with_cat, found, without, alarms
        )

    def pr_curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(thresholds, precision, recall), one point per distinct prediction score."""
        if not self.images:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        scores = np.concatenate([r.scores for r in self.images])
        tps = np.concatenate([r.is_tp for r in self.images])
        order = np.argsort(-scores, kind="stable")
        scores, tps = scores[order], tps[order]
        ctp = np.cumsum(tps)
        cfp = np.cumsum(~tps)
        precision = ctp / np.maximum(ctp + cfp, 1)
        recall = ctp / max(self.num_gt, 1)
        return scores, precision, recall

    def average_precision(self) -> float:
        """AP@IoU threshold, all-point interpolated (area under the monotone PR curve)."""
        _, precision, recall = self.pr_curve()
        if self.num_gt == 0:
            return float("nan")
        r = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
        p = np.concatenate([[1.0], precision, [0.0]])
        p = np.maximum.accumulate(p[::-1])[::-1]
        return float(np.sum((r[1:] - r[:-1]) * p[1:]))

    def best_f1(self) -> OperatingPoint:
        """Operating point with the highest F1 over all observed thresholds."""
        thresholds, _, _ = self.pr_curve()
        candidates = np.unique(thresholds) if len(thresholds) else np.array([1.0])
        return max((self.at(float(t)) for t in candidates), key=lambda op: op.f1)


def evaluate(
    samples: Iterable[tuple[Sequence[Detection], np.ndarray, np.ndarray | None]],
    iou_threshold: float = 0.5,
) -> DetectionEvaluation:
    """Evaluate ``(predictions, gt_boxes, ignore_boxes)`` triples, one per image."""
    return DetectionEvaluation(tuple(match_image(p, g, i, iou_threshold) for p, g, i in samples))


@dataclass(frozen=True, slots=True)
class LatencyStats:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float

    @property
    def fps(self) -> float:
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else float("inf")

    @classmethod
    def from_samples(cls, samples_ms: Sequence[float]) -> LatencyStats:
        x = np.asarray(samples_ms, dtype=float)
        if x.size == 0:
            raise ValueError("no latency samples")
        return cls(
            int(x.size),
            float(x.mean()),
            float(np.percentile(x, 50)),
            float(np.percentile(x, 95)),
            float(x.max()),
        )

    def __str__(self) -> str:
        return (
            f"mean {self.mean_ms:.1f} ms, p50 {self.p50_ms:.1f}, p95 {self.p95_ms:.1f}, "
            f"max {self.max_ms:.1f} (n={self.count}, {self.fps:.1f} FPS)"
        )
