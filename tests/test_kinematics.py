"""Kinematics: checked against MuJoCo, finite differences and round trips."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rcfc.config import Config
from rcfc.robot import kinematics as kin

LIMITS = tuple(j.to_limit() for j in Config().robot.joints)
INIT = (0.0, 0.0, math.pi / 2, 0.0)
# The URDF writes pi/2 as 1.5708 (3.7e-6 rad off); the analytical IK assumes exact right
# angles, so it is exact only to a few micrometres.
ANALYTIC_TOL_M = 1e-5


def random_configs(n: int, seed: int = 0) -> list[tuple[float, ...]]:
    rng = np.random.default_rng(seed)
    return [tuple(rng.uniform(lim.lower_rad, lim.upper_rad) for lim in LIMITS) for _ in range(n)]


# -- forward kinematics -----------------------------------------------------------------------


def test_init_pose_matches_the_firmware_geometry() -> None:
    # Firmware init: TCP at x = L3A + L2B (+ base offset), z = shoulder height + L2A (+-L3B).
    x, y, z = kin.tcp_position(INIT)
    assert x == pytest.approx(0.010 + 0.030 + 0.2802, abs=1e-4)
    assert y == pytest.approx(0.0, abs=ANALYTIC_TOL_M)  # 1.5708 vs pi/2 again
    assert z == pytest.approx(0.12306 + 0.23682 - 0.002, abs=1e-4)


def test_tcp_and_camera_do_not_depend_on_the_gripper() -> None:
    a = kin.forward_kinematics((*INIT[:3], 0.0))
    b = kin.forward_kinematics((*INIT[:3], 1.4))
    np.testing.assert_allclose(a.tcp, b.tcp)
    np.testing.assert_allclose(a.camera, b.camera)


def test_rotations_are_proper() -> None:
    for q in random_configs(20):
        frames = kin.forward_kinematics(q)
        for t in (frames.link3, frames.tcp, frames.camera):
            r = t[:3, :3]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            assert np.linalg.det(r) == pytest.approx(1.0)


def test_wrong_number_of_joints_is_rejected() -> None:
    with pytest.raises(ValueError, match="3 or 4"):
        kin.tcp_position((0.0, 0.0))


@pytest.mark.sim
def test_frames_match_the_mujoco_model() -> None:
    mujoco = pytest.importorskip("mujoco")
    from rcfc.sim.arm import MODEL_PATH

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    # MuJoCo cameras look along -z with +y up; our optical frame is x right, y down, z out.
    mj_to_optical = np.diag([1.0, -1.0, -1.0])
    for q in random_configs(200, seed=1):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        frames = kin.forward_kinematics(q)
        np.testing.assert_allclose(frames.tcp[:3, 3], data.site("tcp").xpos, atol=1e-12)
        np.testing.assert_allclose(
            frames.tcp[:3, :3], data.site("tcp").xmat.reshape(3, 3), atol=1e-12
        )
        cam = data.camera("wrist_camera")
        np.testing.assert_allclose(frames.camera[:3, 3], cam.xpos, atol=1e-12)
        # 1e-4: the MJCF gives the camera axes rounded to four digits.
        np.testing.assert_allclose(
            frames.camera[:3, :3], cam.xmat.reshape(3, 3) @ mj_to_optical, atol=1e-4
        )


# -- Jacobian -----------------------------------------------------------------------------------


@pytest.mark.parametrize("point", [None, (-0.03, -0.25, 0.01)])
def test_jacobian_matches_finite_differences(point: tuple[float, ...] | None) -> None:
    eps = 1e-7
    for q in random_configs(20, seed=2):
        q3 = np.array(q[:3])

        def pos(qv: np.ndarray) -> np.ndarray:
            return kin.tcp_position(qv) if point is None else kin.point_on_forearm(qv, point)

        numeric = np.column_stack(
            [(pos(q3 + eps * e) - pos(q3 - eps * e)) / (2 * eps) for e in np.eye(3)]
        )
        np.testing.assert_allclose(kin.position_jacobian(q, point), numeric, atol=1e-7)


def test_jacobian_is_singular_when_the_arm_is_stretched_out() -> None:
    # Elbow angle where upper arm and forearm (through the TCP) are collinear.
    q = (0.0, 0.3, kin.PHI_UPPER - kin.PHI_FORE)
    assert abs(np.linalg.det(kin.position_jacobian(q))) < 1e-6
    assert abs(np.linalg.det(kin.position_jacobian(INIT))) > 1e-3


# -- inverse kinematics -----------------------------------------------------------------------


def test_analytic_ik_recovers_the_original_configuration() -> None:
    for q in random_configs(300, seed=3):
        target = kin.tcp_position(q)
        solutions = kin.ik_tcp_analytic(target)
        assert solutions, f"no solution for reachable target {target}"
        for sol in solutions:
            np.testing.assert_allclose(kin.tcp_position(sol), target, atol=ANALYTIC_TOL_M)
        closest = min(solutions, key=lambda s: np.linalg.norm(np.subtract(s, q[:3])))
        np.testing.assert_allclose(closest, q[:3], atol=1e-4)


def test_ik_tcp_respects_limits_and_prefers_the_current_configuration() -> None:
    target = kin.tcp_position((0.4, 0.3, 1.2))
    q = kin.ik_tcp(target, LIMITS, current=(0.4, 0.3, 1.2, 0.0))
    assert q is not None
    assert q == pytest.approx((0.4, 0.3, 1.2), abs=1e-4)
    assert kin.within_limits(q, LIMITS)


def test_unreachable_targets_have_no_solution() -> None:
    assert kin.ik_tcp_analytic((1.0, 0.0, 0.2)) == []  # beyond full reach
    assert kin.ik_tcp((0.0, 0.0, -0.3), LIMITS) is None  # below the table, behind limits


def test_numeric_ik_agrees_with_analytic_ik() -> None:
    for q in random_configs(50, seed=4):
        target = kin.tcp_position(q)
        start = np.clip(
            np.array(q[:3]) + 0.3,
            [lim.lower_rad for lim in LIMITS[:3]],
            [lim.upper_rad for lim in LIMITS[:3]],
        )
        result = kin.ik_numeric(target, start, LIMITS)
        assert result.converged, result
        assert kin.within_limits(result.q, LIMITS)
        np.testing.assert_allclose(kin.tcp_position(result.q), target, atol=1e-5)


def test_numeric_ik_reports_unreachable_targets() -> None:
    result = kin.ik_numeric((1.0, 0.0, 0.3), INIT, LIMITS)
    assert not result.converged
    assert result.error_m > 0.1
    assert kin.within_limits(result.q, LIMITS)


def test_camera_look_at_centres_the_target() -> None:
    target = (0.55, 0.2, 0.0)  # a point on the floor, front left
    result = kin.camera_look_at(target, distance_m=0.35, q0=INIT, limits=LIMITS)
    assert result.converged, result
    cam = kin.forward_kinematics(result.q).camera
    to_target = np.subtract(target, cam[:3, 3])
    assert np.linalg.norm(to_target) == pytest.approx(0.35, abs=1e-4)
    # The target projects onto the image centre.
    u, v = kin.project_to_image(result.q, target, focal_px=500.0, center_px=(320.0, 240.0))
    assert (u, v) == pytest.approx((320.0, 240.0), abs=0.05)


def test_projection_signs_follow_the_opencv_convention() -> None:
    q = INIT
    cam = kin.forward_kinematics(q).camera
    centre = cam[:3, 3] + 0.5 * cam[:3, 2]
    right = centre + 0.05 * cam[:3, 0]
    below = centre + 0.05 * cam[:3, 1]
    u0, v0 = kin.project_to_image(q, centre, 500.0, (320.0, 240.0))
    assert kin.project_to_image(q, right, 500.0, (320.0, 240.0))[0] > u0
    assert kin.project_to_image(q, below, 500.0, (320.0, 240.0))[1] > v0
    # In the init pose the image's right is the arm's right (-y).
    assert cam[1, 0] < -0.99
    behind = cam[:3, 3] - 0.5 * cam[:3, 2]
    assert kin.project_to_image(q, behind, 500.0, (320.0, 240.0)) is None
