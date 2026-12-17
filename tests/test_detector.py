from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rcfc.config import PerceptionConfig
from rcfc.perception.detector import (
    YoloCatDetector,
    detections_from_arrays,
    resolve_model_path,
)
from rcfc.perception.types import COCO_CAT_CLASS_ID, Detection

NAMES = {0: "person", 15: "cat", 16: "dog"}


def test_detection_validates_box_and_confidence() -> None:
    d = Detection(10, 20, 30, 60, 0.5)
    assert d.center == (20, 40)
    assert d.area == 800
    with pytest.raises(ValueError, match="corners"):
        Detection(30, 0, 10, 10, 0.5)
    with pytest.raises(ValueError, match="confidence"):
        Detection(0, 0, 1, 1, 1.5)


def test_detections_from_arrays_keeps_cats_sorted_by_confidence() -> None:
    dets = detections_from_arrays(
        np.array([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 2, 2], [0, 0, 1, 1]]),
        np.array([0.4, 0.9, 0.95, 0.05]),
        np.array([15, 15, 16, 15]),
        NAMES,
        track_ids=np.array([3, 7, 8, 9]),
        min_confidence=0.1,
    )
    assert [(d.confidence, d.track_id, d.label) for d in dets] == [(0.9, 7, "cat"), (0.4, 3, "cat")]


def test_resolve_model_path() -> None:
    assert resolve_model_path("yolo26n.pt", Path("data/models")) == str(
        Path("data/models/yolo26n.pt")
    )
    assert resolve_model_path("weights/custom.pt", Path("x")) == str(Path("weights/custom.pt"))


class FakeYolo:
    """Stands in for ultralytics.YOLO: records calls, returns fixed boxes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.predictor = SimpleNamespace(trackers=[SimpleNamespace(reset=self._reset)])
        self.resets = 0

    def _reset(self) -> None:
        self.resets += 1

    def _result(self, with_ids: bool) -> SimpleNamespace:
        boxes = SimpleNamespace(
            xyxy=np.array([[10.0, 10.0, 50.0, 40.0]]),
            conf=np.array([0.8]),
            cls=np.array([15.0]),
            id=np.array([4.0]) if with_ids else None,
        )
        speed = {"preprocess": 1.0, "inference": 5.0, "postprocess": 0.5}
        return SimpleNamespace(boxes=boxes, names=NAMES, speed=speed)

    def predict(self, frame: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append(("predict", kwargs))
        return [self._result(False)]

    def track(self, frame: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append(("track", kwargs))
        return [self._result(True)]


def test_detector_passes_settings_and_converts_results() -> None:
    fake = FakeYolo()
    config = PerceptionConfig(confidence_threshold=0.4, image_size=320, device="cpu")
    detector = YoloCatDetector(config, model=fake)
    frame = np.zeros((48, 64, 3), np.uint8)

    dets = detector.detect(frame)
    kind, kwargs = fake.calls[-1]
    assert kind == "predict"
    assert kwargs["classes"] == [COCO_CAT_CLASS_ID]
    assert kwargs["conf"] == 0.4
    assert kwargs["imgsz"] == 320
    assert kwargs["device"] == "cpu"
    assert dets == [Detection(10, 10, 50, 40, 0.8)]
    assert detector.last_timing is not None
    assert detector.last_timing.inference_ms == 5.0

    detector.detect(frame, confidence=0.01)
    assert fake.calls[-1][1]["conf"] == 0.01

    tracked = detector.track(frame)
    assert fake.calls[-1][0] == "track"
    assert fake.calls[-1][1]["persist"] is True
    assert tracked[0].track_id == 4
    detector.reset_tracker()
    assert fake.resets == 1


def test_perception_config_validates() -> None:
    with pytest.raises(ValueError, match="multiple"):
        PerceptionConfig(image_size=650)
    with pytest.raises(ValueError, match="less than 1"):
        PerceptionConfig(confidence_threshold=1.0)
