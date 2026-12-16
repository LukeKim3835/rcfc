"""Trajectories: minimum-jerk profile, durations, sampled paths, Cartesian lines."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rcfc.config import Config
from rcfc.robot import kinematics as kin
from rcfc.robot import trajectory as tr
from rcfc.robot.types import JointLimit

LIMITS = tuple(j.to_limit() for j in Config().robot.joints)
INIT = (0.0, 0.0, math.pi / 2, 0.0)


def test_min_jerk_profile_boundary_conditions() -> None:
    assert tr.min_jerk(0.0) == (0.0, 0.0, 0.0)
    assert tr.min_jerk(1.0) == pytest.approx((1.0, 0.0, 0.0))
    s, ds, dds = tr.min_jerk(0.5)
    assert s == pytest.approx(0.5)
    assert ds == pytest.approx(tr.MIN_JERK_PEAK_VELOCITY)
    assert dds == pytest.approx(0.0)


def test_min_jerk_peaks_match_the_constants() -> None:
    taus = np.linspace(0, 1, 100001)
    ds = np.array([tr.min_jerk(t)[1] for t in taus])
    dds = np.array([tr.min_jerk(t)[2] for t in taus])
    assert ds.max() == pytest.approx(1.875, abs=1e-6)
    assert np.abs(dds).max() == pytest.approx(10 / math.sqrt(3), abs=1e-4)


def test_min_jerk_derivatives_match_finite_differences() -> None:
    traj = tr.MinJerkTrajectory((0.0, 1.0), (1.2, -0.4), 1.7)
    for t in (0.1, 0.6, 1.3):
        h = 1e-6
        v = (traj.position_at(t + h) - traj.position_at(t - h)) / (2 * h)
        a = (traj.velocity_at(t + h) - traj.velocity_at(t - h)) / (2 * h)
        np.testing.assert_allclose(traj.velocity_at(t), v, atol=1e-6)
        np.testing.assert_allclose(traj.acceleration_at(t), a, atol=1e-5)


def test_duration_respects_velocity_and_acceleration_limits() -> None:
    joints = [JointLimit("a", -3, 3, 1.0, max_acceleration_rad_s2=2.0)]
    d = tr.min_jerk_duration([0.0], [1.0], joints)
    # velocity needs 1.875 s; acceleration needs sqrt(5.774 / 2) = 1.699 s
    assert d == pytest.approx(1.875)
    traj = tr.MinJerkTrajectory((0.0,), (1.0,), d)
    assert traj.peak_velocity[0] == pytest.approx(1.0)
    assert traj.peak_acceleration[0] <= 2.0
    # a big acceleration limit no longer matters; a small one dominates
    joints = [JointLimit("a", -3, 3, 10.0, max_acceleration_rad_s2=0.5)]
    assert tr.min_jerk_duration([0.0], [1.0], joints) == pytest.approx(
        math.sqrt(5.7735 / 0.5), rel=1e-4
    )
    assert tr.min_jerk_duration(
        [0.0], [1.0], [JointLimit("a", -3, 3, 1.0)], velocity_scale=0.5
    ) == pytest.approx(3.75)


def test_sampled_trajectory_interpolates_linearly() -> None:
    traj = tr.SampledTrajectory((0.0, 1.0, 3.0), ((0.0,), (1.0,), (0.0,)))
    assert traj.duration_s == 3.0
    assert traj.position_at(0.5)[0] == pytest.approx(0.5)
    assert traj.position_at(2.0)[0] == pytest.approx(0.5)
    assert traj.position_at(10.0)[0] == pytest.approx(0.0)
    assert traj.velocity_at(2.0)[0] == pytest.approx(-0.5)
    assert tr.peak_velocity(traj)[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("times", "positions"),
    [((0.0,), ((0.0,),)), ((0.0, 0.0), ((0.0,), (1.0,))), ((0.1, 1.0), ((0.0,), (1.0,)))],
)
def test_sampled_trajectory_rejects_bad_input(times, positions) -> None:
    with pytest.raises(ValueError, match=r"sample|times"):
        tr.SampledTrajectory(times, positions)


def test_cartesian_line_keeps_the_tcp_on_the_line() -> None:
    p0 = kin.tcp_position(INIT)
    p1 = np.array([0.30, 0.15, 0.15])
    traj = tr.cartesian_line(INIT, p1, duration_s=2.0, joints=LIMITS)
    times, q = traj.sample()
    assert times[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(q[0], INIT)
    np.testing.assert_allclose(kin.tcp_position(q[-1]), p1, atol=1e-5)
    direction = (p1 - p0) / np.linalg.norm(p1 - p0)
    for qi in q:
        off = kin.tcp_position(qi) - p0
        off_line = off - (off @ direction) * direction
        assert np.linalg.norm(off_line) < 1e-5  # on the straight line
    assert np.all(q[:, 3] == INIT[3])  # gripper untouched
    # minimum-jerk timing along the line: starts slowly
    assert np.linalg.norm(kin.tcp_position(q[1]) - p0) < 0.001


def test_cartesian_line_rejects_unreachable_points() -> None:
    with pytest.raises(tr.PlanningError, match="unreachable"):
        tr.cartesian_line(INIT, (0.9, 0.0, 0.3), 2.0, LIMITS)


def test_cartesian_line_through_the_base_axis_is_rejected() -> None:
    # From front to back over the top, the line passes the base axis: the base would have to
    # turn half a revolution in one sample.
    with pytest.raises(tr.PlanningError):
        tr.cartesian_line(INIT, (-0.2, 0.0, 0.40), 2.0, LIMITS)
