"""App backend (Milestone 4A): auth, status, stop, jobs, photos, WebSocket.

Runs on the mock arm (real clock, short moves) and the synthetic camera; no hardware.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cv2")

from fastapi.testclient import TestClient

from rcfc.app.auth import resolve_token, token_matches
from rcfc.app.camera import SyntheticCamera
from rcfc.app.runtime import Runtime
from rcfc.app.server import create_app
from rcfc.app.store import Store
from rcfc.config import Config, OperationalMode
from rcfc.robot.factory import create_robot

TOKEN = "test-token-0123456789"


def make_runtime(tmp_path: Path, mode: OperationalMode = OperationalMode.SIMULATION) -> Runtime:
    config = Config(mode=mode)
    arm = create_robot(config)
    holder: dict[str, Runtime] = {}
    camera = SyntheticCamera(
        width=160, height=120, fps=30, joints=lambda: holder["rt"].joint_positions()
    )
    runtime = Runtime(arm, camera, Store(tmp_path), config.mode)
    holder["rt"] = runtime
    return runtime


@pytest.fixture
def runtime(tmp_path: Path) -> Runtime:
    return make_runtime(tmp_path)


@pytest.fixture
def client(runtime: Runtime) -> Iterator[TestClient]:
    with TestClient(create_app(runtime, TOKEN)) as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        _wait(lambda: runtime.camera.latest() is not None)
        yield c


def _wait(cond, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


# -- auth ---------------------------------------------------------------------------------


def test_token_is_created_once_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RCFC_APP_TOKEN", raising=False)
    token, source = resolve_token(None, tmp_path)
    assert "new" in source
    again, _ = resolve_token(None, tmp_path)
    assert again == token
    assert len(token) >= 16


def test_env_and_config_tokens_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RCFC_APP_TOKEN", raising=False)
    assert resolve_token("configured-token-123", tmp_path)[0] == "configured-token-123"
    monkeypatch.setenv("RCFC_APP_TOKEN", "from-the-environment")
    assert resolve_token("configured-token-123", tmp_path)[0] == "from-the-environment"
    monkeypatch.setenv("RCFC_APP_TOKEN", "short")
    with pytest.raises(ValueError, match="too short"):
        resolve_token(None, tmp_path)


def test_token_matches() -> None:
    assert token_matches(TOKEN, TOKEN)
    assert not token_matches(TOKEN, None)
    assert not token_matches(TOKEN, TOKEN + "x")


def test_requests_without_token_are_refused(client: TestClient) -> None:
    assert client.get("/api/health", headers={"Authorization": ""}).status_code == 200
    for method, url in [
        ("get", "/api/status"),
        ("post", "/api/stop"),
        ("post", "/api/capture"),
        ("get", "/api/photos"),
        ("post", "/api/ready-pose"),
    ]:
        r = getattr(client, method)(url, headers={"Authorization": "Bearer wrong-token-xxxx"})
        assert r.status_code == 401, url
    # Query-parameter token (for <img> and WebSocket).
    r = client.get(f"/api/status?token={TOKEN}", headers={"Authorization": ""})
    assert r.status_code == 200


# -- status, stop, jobs -------------------------------------------------------------------


def test_status_reports_mode_backend_and_policy(client: TestClient) -> None:
    s = client.get("/api/status").json()
    assert s["mode"] == "simulation"
    assert s["arm"]["backend"] == "mock"
    assert s["arm"]["physical"] is False
    assert s["arm"]["state"] == "idle"
    assert set(s["arm"]["joints_rad"]) == {"base", "shoulder", "elbow", "gripper"}
    assert s["policy"]["velocity_scale"] == 1.0
    assert s["camera"]["simulated"] is True


def test_ready_pose_moves_through_the_guard(client: TestClient, runtime: Runtime) -> None:
    r = client.post("/api/ready-pose")
    assert r.status_code == 200
    assert r.json()["name"] == "ready_pose"
    # One job at a time.
    assert client.post("/api/ready-pose").status_code == 409
    _wait(lambda: runtime.job is None)
    s = client.get("/api/status").json()
    assert s["job"]["state"] == "done"
    assert s["arm"]["joints_rad"]["elbow"] == pytest.approx(1.5708, abs=1e-3)
    assert runtime.arm.get_telemetry().commands_accepted == 1


def test_stop_cancels_a_running_job_and_holds_position(
    client: TestClient, runtime: Runtime
) -> None:
    client.post("/api/ready-pose")
    _wait(lambda: (runtime.joint_positions() or (0, 0, 0))[2] > 0.2)
    r = client.post("/api/stop")
    assert r.status_code == 200
    body = r.json()
    assert body["job_cancelled"] == "ready_pose"
    assert body["command_ms"] < 50
    _wait(lambda: runtime.job is None)
    s = client.get("/api/status").json()
    assert s["job"]["state"] == "cancelled"
    assert s["arm"]["state"] == "idle"
    held = s["arm"]["joints_rad"]["elbow"]
    assert 0.0 < held < 1.5708  # stopped part-way, not completed
    time.sleep(0.2)
    assert client.get("/api/status").json()["arm"]["joints_rad"]["elbow"] == pytest.approx(held)
    # The standstill time is measured and logged.
    _wait(lambda: runtime.store.list_events("stop"))
    event = runtime.store.list_events("stop")[0]["data"]
    assert event["standstill_ms"] is not None
    assert event["source"] == "app-http"


def test_stop_when_idle_is_accepted(client: TestClient) -> None:
    r = client.post("/api/stop")
    assert r.status_code == 200
    assert r.json()["job_cancelled"] is None


def test_unattended_mode_moves_slower(tmp_path: Path) -> None:
    rt = make_runtime(tmp_path, OperationalMode.UNATTENDED_MONITORING)
    with TestClient(create_app(rt, TOKEN)) as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        assert c.get("/api/status").json()["policy"]["velocity_scale"] == 0.25
        c.post("/api/ready-pose")
        _wait(lambda: rt.job is None, timeout=10)
        assert c.get("/api/status").json()["job"]["state"] == "done"


# -- photos -------------------------------------------------------------------------------


def test_capture_list_get_delete(client: TestClient, runtime: Runtime) -> None:
    r = client.post("/api/capture")
    assert r.status_code == 200
    photo = r.json()
    assert photo["trigger"] == "manual"
    assert photo["simulated"] is True
    assert (photo["width"], photo["height"]) == (160, 120)
    listed = client.get("/api/photos").json()
    assert [p["id"] for p in listed] == [photo["id"]]
    img = client.get(f"/api/photos/{photo['id']}/image")
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/jpeg"
    assert img.content[:2] == b"\xff\xd8"
    assert client.get("/api/status").json()["photos"] == 1
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200
    assert client.get("/api/photos").json() == []
    assert client.get(f"/api/photos/{photo['id']}/image").status_code == 404
    assert not any(runtime.store.photo_dir.iterdir())


def test_photo_pagination(client: TestClient) -> None:
    ids = [client.post("/api/capture").json()["id"] for _ in range(3)]
    page = client.get("/api/photos?limit=2").json()
    assert [p["id"] for p in page] == ids[::-1][:2]
    rest = client.get(f"/api/photos?before_id={page[-1]['id']}").json()
    assert [p["id"] for p in rest] == [ids[0]]


def test_frame_jpg(client: TestClient) -> None:
    r = client.get("/api/frame.jpg")
    assert r.status_code == 200
    assert r.content[:2] == b"\xff\xd8"


def test_store_survives_restart(tmp_path: Path) -> None:
    store = Store(tmp_path)
    p = store.add_photo(
        b"\xff\xd8jpeg",
        width=1,
        height=1,
        trigger="find",
        camera="x",
        simulated=False,
        confidence=0.8,
        bbox=(1, 2, 3, 4),
    )
    store.add_event("stop", {"standstill_ms": 12.0})
    store.close()
    again = Store(tmp_path)
    got = again.get_photo(p.id)
    assert got is not None
    assert got.bbox == (1, 2, 3, 4)
    assert got.confidence == pytest.approx(0.8)
    assert again.list_events("stop")[0]["data"] == {"standstill_ms": 12.0}


# -- WebSocket ----------------------------------------------------------------------------


def test_websocket_status_events_and_stop(client: TestClient, runtime: Runtime) -> None:
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        first = ws.receive_json()
        assert first["type"] == "status"
        client.post("/api/capture")
        seen = set()
        for _ in range(50):
            msg = ws.receive_json()
            seen.add(msg["type"])
            if msg["type"] == "photo":
                break
        assert "photo" in seen
        client.post("/api/ready-pose")
        _wait(lambda: runtime.arm_status().state == "moving")
        ws.send_json({"type": "stop"})
        for _ in range(100):
            msg = ws.receive_json()
            if msg["type"] == "stop":
                assert msg["source"] == "app-ws"
                break
        else:
            pytest.fail("no stop event")
        _wait(lambda: runtime.job is None)
        assert runtime.last_stop is not None


def test_websocket_rejects_wrong_token(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws?token=nope") as ws:
        ws.receive_json()


# -- the phone app (static files) -----------------------------------------------------------


def test_serves_the_built_phone_app(runtime: Runtime, tmp_path: Path) -> None:
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<html>rcfc app</html>")
    (web / "assets" / "app.js").write_text("console.log(1)")
    with TestClient(create_app(runtime, TOKEN, web_dir=web)) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert "rcfc app" in r.text
        assert r.headers["cache-control"] == "no-cache"
        assert c.get("/assets/app.js").status_code == 200
        # API routes still win over the static mount, and still need the token.
        assert c.get("/api/status").status_code == 401
        assert c.get("/api/health").json()["ok"] is True


def test_explains_how_to_build_the_app_when_missing(runtime: Runtime, tmp_path: Path) -> None:
    with TestClient(create_app(runtime, TOKEN, web_dir=tmp_path / "nothing")) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert "npm run build" in r.text
