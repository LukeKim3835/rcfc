"""Official mesh handling: checksums, fetching (no network), clipping, and model variants."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from rcfc.sim import meshes
from rcfc.sim.meshes import MESH_SHA256, clip_to_box, fetch_meshes, missing_or_modified


def test_an_empty_folder_misses_every_mesh(tmp_path) -> None:
    assert missing_or_modified(tmp_path) == list(MESH_SHA256)


def test_a_modified_mesh_is_not_accepted(tmp_path) -> None:
    (tmp_path / "link1.stl").write_bytes(b"not the official file")
    assert "link1.stl" in missing_or_modified(tmp_path)


def test_mesh_dir_can_be_overridden(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(meshes.MESH_DIR_ENV, str(tmp_path))
    assert meshes.default_mesh_dir() == tmp_path


def test_fetch_refuses_a_download_with_the_wrong_checksum(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(meshes.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"bad"))
    with pytest.raises(RuntimeError, match="does not match"):
        fetch_meshes(tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing half-written


def test_fetch_writes_verified_files(tmp_path, monkeypatch) -> None:
    content = b"pretend mesh"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(meshes, "MESH_SHA256", {"part.stl": digest})
    monkeypatch.setattr(meshes.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content))
    assert fetch_meshes(tmp_path) == [tmp_path / "part.stl"]
    assert fetch_meshes(tmp_path) == []  # already there and verified


def test_clip_to_box_keeps_the_part_inside() -> None:
    triangle = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    points = clip_to_box(triangle, ((0, -np.inf, 1.0),))
    expected = {(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 2.0, 0.0)}
    assert {tuple(p) for p in points} == expected
    assert len(clip_to_box(triangle, ((2, 1.0, 2.0),))) == 0
    assert len(clip_to_box(triangle, ())) == 3


@pytest.mark.sim
def test_without_meshes_the_model_falls_back_to_boxes(tmp_path) -> None:
    pytest.importorskip("mujoco")
    from rcfc.sim.model import load_model

    model = load_model(mesh_dir=tmp_path)
    assert model.nmesh == 0
    assert model.geom("link2_box").contype == 1
    with pytest.raises(FileNotFoundError, match="fetch-meshes"):
        load_model(meshes=True, mesh_dir=tmp_path)


@pytest.mark.sim
@pytest.mark.skipif(not meshes.meshes_available(), reason="official meshes not fetched")
def test_with_meshes_the_boxes_stop_colliding() -> None:
    pytest.importorskip("mujoco")
    from rcfc.sim.model import HIDDEN_GROUP, load_model

    model = load_model(meshes=True)
    assert model.geom("link2_box").contype == 0
    assert model.geom("link2_box").group == HIDDEN_GROUP
    assert model.geom("link2_mesh").contype == 0  # drawing only
    assert model.geom("upper_arm_hull").contype == 1
    assert model.geom("base_foot_left_hull").contype == 0  # sits on the floor
    # Same kinematics and masses as the box model.
    boxes = load_model(meshes=False)
    np.testing.assert_allclose(model.body_mass, boxes.body_mass)
    np.testing.assert_allclose(model.body_pos, boxes.body_pos)
