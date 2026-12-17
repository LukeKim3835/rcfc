"""Live view and Find My Cat (Milestone 4B), on the mock arm with the simulated wrist
camera (schematic renderer: no OpenGL needed) and the simulated detector."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cv2")

from fastapi.testclient import TestClient

from rcfc.app.camera import Camera, CameraFrame
from rcfc.app.detection import SimulatedCatDetector
from rcfc.app.find import FindConfig, FindMyCat
from rcfc.app.runtime import Runtime
from rcfc.app.serve import resolve_backend
from rcfc.app.server import create_app
from rcfc.app.sources import APP_CAT, SimulatedCat, SimWristCamera, render_lite
from rcfc.app.store import Store
from rcfc.config import Config, RobotBackend
from rcfc.perception.servo import WATCH_POSE, CameraIntrinsics
from rcfc.perception.types import Detection
from rcfc.robot.factory import create_robot

TOKEN = "test-token-0123456789"


def _wait(cond, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


def sim_runtime(tmp_path: Path, cat_start: tuple[float, float]) -> Runtime:
    arm = create_robot(Config())  # mock backend, guarded
    holder: dict[str, Runtime] = {}
    camera = SimWristCamera(
        lambda: holder["rt"].joint_positions(),
        renderer="lite",
        cat=SimulatedCat(0, replace(APP_CAT, start=cat_start, max_pause_s=30.0)),
    )
    rt = Runtime(arm, camera, Store(tmp_path), Config().mode)
    holder["rt"] = rt
    rt.finder = FindMyCat(rt, SimulatedCatDetector(camera.intrinsics, seed=1), camera.intrinsics)
    return rt


@pytest.fixture
def client_rt(tmp_path: Path) -> Iterator[tuple[TestClient, Runtime]]:
    # Cat to the left of the robot: the camera has to turn to find it.
    rt = sim_runtime(tmp_path, cat_start=(0.5, 0.75))
    with TestClient(create_app(rt, TOKEN)) as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        _wait(lambda: rt.camera.latest() is not None)
        yield c, rt


def test_render_lite_shows_the_cat_in_front() -> None:
    intr = CameraIntrinsics()
    q = (*WATCH_POSE, 0.0)
    with_cat = render_lite(q, (0.9, 0.0), 0.0, intr)
    away = render_lite(q, (0.0, -1.2), 0.0, intr)  # behind the camera's view
    assert with_cat.shape == (480, 640, 3)
    cat_color = np.all(with_cat == (60, 100, 140), axis=-1)
    assert cat_color.sum() > 2000
    assert np.all(away == (60, 100, 140), axis=-1).sum() == 0


def test_backend_defaults_to_mujoco_only_when_not_configured() -> None:
    pytest.importorskip("mujoco")
    assert resolve_backend(Config(), None).robot.backend is RobotBackend.MUJOCO
    explicit = Config.model_validate({"robot": {"backend": "mock"}})
    assert resolve_backend(explicit, None).robot.backend is RobotBackend.MOCK
    assert resolve_backend(Config(), "mock").robot.backend is RobotBackend.MOCK
    with pytest.raises(ValueError, match="simulated"):
        resolve_backend(Config(), "waveshare")


def test_mjpeg_stream(client_rt: tuple[TestClient, Runtime]) -> None:
    client, _ = client_rt
    r = client.get(f"/stream.mjpg?token={TOKEN}&frames=2", headers={"Authorization": ""})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
    parts = r.content.split(b"--rcfcframe\r\n")[1:]
    assert len(parts) == 2
    for part in parts:
        head, body = part.split(b"\r\n\r\n", 1)
        assert b"image/jpeg" in head
        length = int(head.split(b"Content-Length: ")[1])
        assert body[:2] == b"\xff\xd8"
        assert len(body) == length + 2  # + trailing CRLF
    assert client.get("/stream.mjpg?frames=1", headers={"Authorization": ""}).status_code == 401


def test_find_my_cat_searches_aims_and_takes_a_photo(
    client_rt: tuple[TestClient, Runtime],
) -> None:
    client, rt = client_rt
    r = client.post("/api/find")
    assert r.status_code == 200
    assert client.post("/api/find").status_code == 409
    _wait(lambda: rt.job is None, timeout=40)
    job = client.get("/api/status").json()["job"]
    assert job["name"] == "find"
    assert job["state"] == "done", job
    result = job["result"]
    assert result["found"] is True
    assert result["error_px"] <= 64
    assert result["time_s"] < 30
    photo = client.get(f"/api/photos/{result['photo_id']}").json()
    assert photo["trigger"] == "find"
    assert photo["confidence"] is not None
    # The base turned left towards the cat (positive yaw), through the guard.
    assert rt.joint_positions()[0] > 0.3
    assert rt.arm.get_telemetry().commands_accepted >= 2
    assert rt.store.list_events("job_done")[0]["data"]["found"] is True


def test_stop_cancels_find(client_rt: tuple[TestClient, Runtime]) -> None:
    client, rt = client_rt
    client.post("/api/find")
    _wait(lambda: rt.arm_status().state == "moving")
    client.post("/api/stop")
    _wait(lambda: rt.job is None)
    s = client.get("/api/status").json()
    assert s["job"]["state"] == "cancelled"
    assert s["arm"]["state"] == "idle"
    before = rt.arm.get_telemetry().commands_accepted
    time.sleep(0.5)
    assert rt.arm.get_telemetry().commands_accepted == before  # nothing moves afterwards
    assert client.get("/api/photos").json() == []


class _FixedCamera(Camera):
    """A camera not on the arm (like a webcam) that always sees the same image."""

    name = "fixed"

    def _grab(self) -> tuple[np.ndarray, dict[str, Any]]:
        return np.zeros((120, 160, 3), np.uint8), {}


class _AlwaysCat:
    name = "fake"

    def detect(self, frame: CameraFrame) -> list[Detection]:
        return [Detection(10, 10, 50, 40, 0.9)]


def test_find_with_a_fixed_camera_only_watches(tmp_path: Path) -> None:
    arm = create_robot(Config())
    camera = _FixedCamera(fps=30)
    rt = Runtime(arm, camera, Store(tmp_path), Config().mode)
    rt.finder = FindMyCat(rt, _AlwaysCat(), config=FindConfig(timeout_s=5))
    rt.start()
    try:
        job = rt.finder.start()
        _wait(lambda: rt.job is None)
        assert job.state == "done"
        assert job.result["found"] is True
        assert arm.get_telemetry().commands_accepted == 0  # the arm never moved
    finally:
        rt.close()


def test_find_gives_up_after_the_timeout(tmp_path: Path) -> None:
    arm = create_robot(Config())
    camera = _FixedCamera(fps=30)
    rt = Runtime(arm, camera, Store(tmp_path), Config().mode)

    class _NoCat:
        name = "none"

        def detect(self, frame: CameraFrame) -> list[Detection]:
            return []

    rt.finder = FindMyCat(rt, _NoCat(), config=FindConfig(timeout_s=1.0))
    rt.start()
    try:
        job = rt.finder.start()
        _wait(lambda: rt.job is None)
        assert job.state == "done"
        assert job.result["found"] is False
        assert rt.store.count_photos() == 0
    finally:
        rt.close()
