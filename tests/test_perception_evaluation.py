import math

import numpy as np
import pytest

from rcfc.perception.benchmark import run_benchmark
from rcfc.perception.datasets import EvalImage, EvalSet
from rcfc.perception.evaluation import LatencyStats, evaluate, iou_matrix, match_image
from rcfc.perception.types import Detection


def det(x1: float, y1: float, x2: float, y2: float, conf: float) -> Detection:
    return Detection(x1, y1, x2, y2, conf)


def test_iou_matrix_known_values() -> None:
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0, 0.0]])


def test_greedy_matching_counts_duplicates_as_false_positives() -> None:
    gt = np.array([[0, 0, 10, 10]])
    r = match_image([det(0, 0, 10, 10, 0.9), det(1, 1, 10, 10, 0.8)], gt)
    assert r.is_tp.tolist() == [True, False]
    assert r.scores.tolist() == [0.9, 0.8]
    assert r.num_gt == 1


def test_low_iou_is_a_false_positive_and_a_miss() -> None:
    r = match_image([det(0, 0, 10, 10, 0.9)], np.array([[6, 0, 16, 10]]))
    assert r.is_tp.tolist() == [False]


def test_predictions_on_ignore_regions_are_not_counted() -> None:
    ignore = np.array([[0, 0, 100, 100]])
    r = match_image([det(10, 10, 30, 30, 0.9)], np.zeros((0, 4)), ignore)
    assert len(r.scores) == 0
    assert r.num_gt == 0


def test_operating_point_and_image_level_rates() -> None:
    gt = np.array([[0, 0, 10, 10]])
    none = np.zeros((0, 4))
    ev = evaluate(
        [
            ([det(0, 0, 10, 10, 0.9)], gt, None),  # found
            ([det(0, 0, 10, 10, 0.2)], gt, None),  # found only at a low threshold
            ([det(50, 50, 60, 60, 0.6)], none, None),  # false alarm on a cat-free image
            ([], none, None),
        ]
    )
    op = ev.at(0.5)
    assert (op.tp, op.fp, op.fn) == (1, 1, 1)
    assert op.precision == pytest.approx(0.5)
    assert op.recall == pytest.approx(0.5)
    assert op.image_recall == pytest.approx(0.5)
    assert op.image_false_alarm_rate == pytest.approx(0.5)
    low = ev.at(0.1)
    assert (low.tp, low.fp, low.fn) == (2, 1, 0)


def test_average_precision_perfect_and_ranked() -> None:
    gt = np.array([[0, 0, 10, 10]])
    perfect = evaluate([([det(0, 0, 10, 10, 0.9)], gt, None)] * 3)
    assert perfect.average_precision() == pytest.approx(1.0)
    # Ranking: TP (0.9), FP (0.8), TP (0.7) over 2 GT -> AP = 0.5*1 + 0.5*(2/3).
    ev = evaluate(
        [
            ([det(0, 0, 10, 10, 0.9)], gt, None),
            ([det(0, 0, 10, 10, 0.8)], np.zeros((0, 4)), None),
            ([det(0, 0, 10, 10, 0.7)], gt, None),
        ]
    )
    assert ev.average_precision() == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert ev.best_f1().f1 == pytest.approx(0.8)


def test_rates_without_samples_are_nan() -> None:
    op = evaluate([]).at(0.5)
    assert math.isnan(op.precision)
    assert math.isnan(op.image_recall)


def test_latency_stats() -> None:
    s = LatencyStats.from_samples([10, 20, 30, 40])
    assert s.mean_ms == pytest.approx(25)
    assert s.p50_ms == pytest.approx(25)
    assert s.max_ms == 40
    assert s.fps == pytest.approx(40)
    with pytest.raises(ValueError, match="no latency"):
        LatencyStats.from_samples([])


def test_run_benchmark_with_a_fake_detector() -> None:
    evalset = EvalSet(
        "toy",
        "",
        "images",
        "normalized",
        [
            EvalImage("a.jpg", "cat", [[0.0, 0.0, 0.5, 0.5]]),
            EvalImage("b.jpg", "negative"),
        ],
    )
    frames = {"a.jpg": np.zeros((100, 200, 3), np.uint8), "b.jpg": np.ones((100, 200, 3))}
    calls = []

    def detect(img: np.ndarray) -> list[Detection]:
        calls.append(img)
        return [det(0, 0, 100, 50, 0.9)] if img.max() == 0 else [det(0, 0, 5, 5, 0.3)]

    result = run_benchmark(
        evalset,
        detect,
        read_image=lambda p: frames[p.name],
        timing=lambda: (12.0, 10.0),
        warmup=2,
    )
    assert len(calls) == 4  # two warm-up calls are not measured
    summary = result.summary(0.25)
    assert summary["at_threshold"]["tp"] == 1
    assert summary["at_threshold"]["images_without_cat_false_alarm"] == 1
    assert summary["false_alarm_rate_by_tag"] == {"negative": 1.0}
    assert summary["latency_ms"]["count"] == 2
    assert result.subset("cat").num_gt == 1
