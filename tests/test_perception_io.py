"""Frame sources, overlay and the `rcfc detect` command, without a model (needs OpenCV)."""

from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rcfc import cli  # noqa: E402
from rcfc.config import PerceptionConfig  # noqa: E402
from rcfc.perception.detector import Timing  # noqa: E402
from rcfc.perception.overlay import draw_detections  # noqa: E402
from rcfc.perception.sources import ImageSource, open_source  # noqa: E402
from rcfc.perception.types import Detection  # noqa: E402


def _write_images(folder: Path, n: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((40, 60, 3), i * 40, np.uint8)
        cv2.imwrite(str(folder / f"img{i}.png"), img)


def test_image_folder_source(tmp_path: Path) -> None:
    _write_images(tmp_path / "imgs", 3)
    (tmp_path / "imgs" / "notes.txt").write_text("not an image")
    with ImageSource(tmp_path / "imgs") as src:
        frames = list(src)
    assert [f.name for f in frames] == ["img0.png", "img1.png", "img2.png"]
    assert frames[1].image.shape == (40, 60, 3)
    assert int(frames[2].image[0, 0, 0]) == 80


def test_video_file_source(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 50, np.uint8))
    writer.release()
    with open_source(video=path) as src:
        frames = list(src)
    assert len(frames) == 5
    assert frames[2].timestamp_s == pytest.approx(0.2)


def test_open_source_needs_exactly_one_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        open_source()
    with pytest.raises(RuntimeError, match="no such video"):
        open_source(video=tmp_path / "missing.mp4")


def test_overlay_draws_without_changing_the_input() -> None:
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw_detections(img, [Detection(10, 10, 60, 60, 0.9, track_id=2)], "status")
    assert img.max() == 0
    assert out.max() > 0


class FakeDetector:
    def __init__(self) -> None:
        self.config = PerceptionConfig(model="fake.pt")
        self.device = "cpu"
        self.last_timing: Timing | None = None

    def detect(self, image: np.ndarray, confidence: float | None = None) -> list[Detection]:
        self.last_timing = Timing(total_ms=7.0)
        return [Detection(1, 1, 20, 20, 0.7)] if image.mean() > 0 else []

    track = detect


def test_detect_command_on_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RCFC_CONFIG", raising=False)
    _write_images(tmp_path / "imgs", 2)
    monkeypatch.setattr(cli, "_make_detector", lambda _args: FakeDetector())
    assert cli.main(["detect", "--image", "imgs", "--no-show", "--save", "out.avi"]) == 0
    out = capsys.readouterr().out
    assert "img0.png: 0 cat(s)" in out
    assert "img1.png: 1 cat(s) cat 0.70" in out
    assert "frames with a cat: 1/2" in out
    assert (tmp_path / "out.avi").stat().st_size > 0
