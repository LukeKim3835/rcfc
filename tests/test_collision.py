"""Collision checks: geometry helpers, known poses, coverage of the official meshes, and
agreement with the MuJoCo model."""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rcfc.config import Config
from rcfc.robot.collision import (
    CAMERA_CAPSULES,
    CAPSULES,
    ELBOW_FOLD_CONTACT_RAD,
    FOLDING,
    MOVING,
    STATIC,
    TABLE_CHECKED,
    UPPER_ARM,
    CollisionChecker,
    segment_distance,
)
from rcfc.robot.trajectory import MinJerkTrajectory
from rcfc.sim import MODEL_PATH
from rcfc.sim.meshes import clip_to_box, default_mesh_dir, meshes_available, read_stl

LIMITS = tuple(j.to_limit() for j in Config().robot.joints)
INIT = (0.0, 0.0, math.pi / 2, 0.0)
CHECKER = CollisionChecker()


def v(*xs: float) -> np.ndarray:
    return np.array(xs, dtype=float)


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        ((v(0, 0, 0), v(1, 0, 0), v(0, 1, 0), v(1, 1, 0)), 1.0),  # parallel
        ((v(0, 0, 0), v(1, 0, 0), v(0.5, -1, 1), v(0.5, 1, 1)), 1.0),  # crossing, offset
        ((v(0, 0, 0), v(1, 0, 0), v(2, 0, 0), v(3, 0, 0)), 1.0),  # collinear, end to end
        ((v(0, 0, 0), v(0, 0, 0), v(0, 3, 4), v(0, 3, 4)), 5.0),  # two points
        ((v(0, 0, 0), v(1, 0, 0), v(0.5, 0, 0), v(0.5, 0, 0)), 0.0),  # point on segment
    ],
)
def test_segment_distance(segments, expected) -> None:
    assert segment_distance(*segments) == pytest.approx(expected)


def test_safe_poses_are_clear() -> None:
    for q in [INIT, (1.2, 0.6, 1.9, 1.2), (-1.2, -0.3, 0.9, 0.0), (0.0, 0.0, 0.0, 0.0)]:
        assert CHECKER.check(q) == [], q


def test_folding_into_the_table_and_base_is_detected() -> None:
    problems = CHECKER.check((0.0, 1.5708, 2.95, 0.0))
    assert any("table" in p for p in problems)
    assert any("hits the base" in p for p in problems)


def test_trajectory_check_reports_the_first_collision() -> None:
    path = MinJerkTrajectory(INIT, (0.0, 1.5708, 2.95, 0.0), 2.0)
    problems = CHECKER.check_trajectory(path)
    assert len(problems) == 1
    assert problems[0].startswith("collision at t=")
    assert CHECKER.check_trajectory(MinJerkTrajectory(INIT, (1.0, 0.3, 1.2, 0.5), 2.0)) == []


def test_folding_the_elbow_onto_the_upper_arm_is_detected() -> None:
    limit = CHECKER.elbow_fold_limit_rad()
    assert limit < ELBOW_FOLD_CONTACT_RAD
    assert not any("folds" in p for p in CHECKER.check((0.0, -0.5, limit - 0.01, 0.0)))
    assert any(
        "folds onto the upper arm" in p for p in CHECKER.check((0.0, -0.5, limit + 0.01, 0.0))
    )
    # The configured elbow range stays clear of the fold (with the default margin).
    elbow = next(lim for lim in LIMITS if lim.name == "elbow")
    assert elbow.upper_rad < limit


def _inside_box(point: np.ndarray, piece: tuple[tuple[int, float, float], ...]) -> bool:
    return all(lo <= point[axis] <= hi for axis, lo, hi in piece)


def test_mesh_pieces_cover_their_whole_mesh() -> None:
    """The pieces of each mesh must tile space, or part of the mesh would have no capsule."""
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.4, 0.4, size=(5000, 3))
    points[:100] = np.round(points[:100], 2)  # include points exactly on cut planes
    for mesh in {c.mesh for c in CAPSULES if c.mesh}:
        pieces = [c.piece for c in CAPSULES if c.mesh == mesh]
        for p in points:
            assert any(_inside_box(p, piece) for piece in pieces), (mesh, p)


def _camera_boxes() -> list[np.ndarray]:
    """Corners of the MJCF camera housing and riser boxes in the link3 frame."""
    root = ET.parse(MODEL_PATH).getroot()
    mount = root.find(".//body[@name='wrist_camera_mount']")
    origin = np.array([float(x) for x in mount.get("pos").split()])
    boxes = []
    for geom in mount.findall("geom"):
        centre = origin + np.array([float(x) for x in geom.get("pos", "0 0 0").split()])
        half = np.array([float(x) for x in geom.get("size").split()])
        boxes.append(centre + half * np.array(list(itertools.product((-1, 1), repeat=3))))
    return boxes


def test_camera_capsules_contain_the_camera_boxes() -> None:
    for capsule, corners in zip(CAMERA_CAPSULES, _camera_boxes(), strict=True):
        a, b = np.asarray(capsule.a), np.asarray(capsule.b)
        for corner in corners:
            assert segment_distance(corner, corner, a, b) <= capsule.radius, capsule.name


# -- against the official meshes (skipped until `rcfc fetch-meshes` has run) -------------

needs_meshes = pytest.mark.skipif(
    not meshes_available(), reason="official meshes not fetched (uv run rcfc fetch-meshes)"
)


@needs_meshes
def test_every_mesh_piece_lies_inside_its_capsule() -> None:
    """Containment of every corner of a piece = containment of its convex hull (capsules
    are convex), so this is a proof, not a sample, that the capsules cover the meshes."""
    for capsule in CAPSULES:
        points = clip_to_box(read_stl(default_mesh_dir() / capsule.mesh), capsule.piece)
        assert len(points) > 0, capsule.name
        a, b = np.asarray(capsule.a), np.asarray(capsule.b)
        worst = max(segment_distance(p, p, a, b) for p in points)
        assert worst <= capsule.radius, (capsule.name, worst)


def _hull_geoms(model):
    def geom(name: str) -> int:
        mjcf = "wrist_" + name if name.startswith("camera_") else name + "_hull"
        return model.geom(mjcf).id

    return geom


@pytest.mark.sim
@needs_meshes
def test_checker_is_conservative_compared_with_mujoco_meshes() -> None:
    """Whenever the MuJoCo model's mesh hulls touch the table, the base turret, or (upper
    arm vs forearm) each other, our capsules must report a collision too: no false
    negatives. Margins 0 for a fair comparison."""
    mujoco = pytest.importorskip("mujoco")
    from rcfc.sim.model import load_model

    model = load_model(meshes=True)
    data = mujoco.MjData(model)
    geom = _hull_geoms(model)
    floor = model.geom("floor").id
    pairs = (
        [(floor, geom(n)) for n in TABLE_CHECKED]
        + [(geom(s), geom(n)) for s in STATIC for n in MOVING]
        + [(geom(u), geom(n)) for u in UPPER_ARM for n in FOLDING]
    )
    checker = CollisionChecker(table_margin_m=0.0, self_margin_m=0.0)
    fromto = np.zeros(6)

    rng = np.random.default_rng(5)
    mujoco_hits = flagged = 0
    for _ in range(3000):
        q = [rng.uniform(lim.lower_rad, lim.upper_rad) for lim in LIMITS]
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        hit = any(mujoco.mj_geomDistance(model, data, a, b, 0.05, fromto) < 0 for a, b in pairs)
        ours = bool(checker.check(q))
        mujoco_hits += hit
        flagged += ours
        assert ours or not hit, f"MuJoCo finds a collision our checker misses at q={q}"
    assert mujoco_hits > 100  # the sample really contains collisions
    assert flagged < 1.1 * mujoco_hits  # conservative, but only slightly


@pytest.mark.sim
@needs_meshes
def test_elbow_fold_bound_matches_the_mesh_hulls() -> None:
    """Below the fold contact angle the folding parts never touch the upper arm, and the
    margin rule  e <= contact - m / rate  really leaves a gap of at least m."""
    mujoco = pytest.importorskip("mujoco")
    from rcfc.sim.model import load_model

    model = load_model(meshes=True)
    data = mujoco.MjData(model)
    geom = _hull_geoms(model)
    fromto = np.zeros(6)

    def gap(elbow: float, gripper: float) -> float:
        data.qpos[:] = (0.0, 0.0, elbow, gripper)
        mujoco.mj_forward(model, data)
        return min(
            mujoco.mj_geomDistance(model, data, geom(u), geom(n), 0.5, fromto)
            for u in UPPER_ARM
            for n in FOLDING
        )

    elbow = next(lim for lim in LIMITS if lim.name == "elbow")
    for gripper in (0.0, 0.5, 1.0, 1.5):
        for e in np.linspace(elbow.lower_rad, ELBOW_FOLD_CONTACT_RAD, 25):
            assert gap(float(e), gripper) >= 0.0, (e, gripper)
        for margin in (0.005, 0.01, 0.02):
            limit = CollisionChecker(self_margin_m=margin).elbow_fold_limit_rad()
            assert gap(limit, gripper) >= margin, (margin, gripper)
