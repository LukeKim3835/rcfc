"""Collision checks: geometry helpers, known poses, and agreement with the MuJoCo model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rcfc.config import Config
from rcfc.robot.collision import CollisionChecker, segment_distance
from rcfc.robot.trajectory import MinJerkTrajectory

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


@pytest.mark.sim
def test_checker_is_conservative_compared_with_mujoco() -> None:
    """Whenever the MuJoCo model's boxes touch the table or the base, our capsules must
    report a collision too (no false negatives). Uses margin 0 for a fair comparison."""
    mujoco = pytest.importorskip("mujoco")
    from rcfc.sim.arm import MODEL_PATH

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    checker = CollisionChecker(table_margin_m=0.0, self_margin_m=0.0)
    moving = ["link2_box", "link3_box", "gripper_box", "wrist_camera_housing", "wrist_camera_riser"]
    pairs = [("floor", g) for g in moving] + [
        (base, g) for base in ("base_box", "link1_box") for g in moving[1:]
    ]
    pair_ids = [(model.geom(a).id, model.geom(b).id) for a, b in pairs]
    fromto = np.zeros(6)

    rng = np.random.default_rng(5)
    mujoco_hits = flagged = 0
    for _ in range(3000):
        q = [rng.uniform(lim.lower_rad, lim.upper_rad) for lim in LIMITS]
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        hit = any(mujoco.mj_geomDistance(model, data, a, b, 0.05, fromto) < 0 for a, b in pair_ids)
        ours = bool(checker.check(q))
        mujoco_hits += hit
        flagged += ours
        assert ours or not hit, f"MuJoCo finds a collision our checker misses at q={q}"
    assert mujoco_hits > 100  # the sample really contains collisions
    assert flagged < 1.5 * mujoco_hits  # conservative, but not wildly so
