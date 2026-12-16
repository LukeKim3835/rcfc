import math

import pytest

from rcfc.config import OperationalMode
from rcfc.robot.errors import CommandRejectedError, NotConnectedError
from rcfc.robot.mock import MockRobotArm
from rcfc.robot.types import ArmState, JointLimit
from rcfc.safety.guard import SafetyGuard
from rcfc.safety.modes import POLICIES, policy_for
from rcfc.safety.validation import validate_joint_command

from .conftest import TEST_JOINTS


def validate(target, duration_s=1.0, current=(0.0, 0.0), mode=OperationalMode.SIMULATION, **kw):
    return validate_joint_command(
        current_rad=current,
        target_rad=target,
        duration_s=duration_s,
        joints=TEST_JOINTS,
        policy=policy_for(mode),
        is_physical=kw.pop("is_physical", False),
        **kw,
    )


def test_every_mode_has_a_policy() -> None:
    assert set(POLICIES) == set(OperationalMode)


def test_unattended_monitoring_is_slow_and_never_plays() -> None:
    policy = policy_for(OperationalMode.UNATTENDED_MONITORING)
    assert policy.motion_allowed
    assert policy.velocity_scale == 0.25
    assert not policy.play_allowed
    assert policy.physical_motion_requires_validation


def test_valid_command_has_no_violations() -> None:
    assert validate([0.5, 1.0]) == []


def test_limits_are_inclusive() -> None:
    assert validate([1.0, -0.5], duration_s=10.0) == []


@pytest.mark.parametrize(
    ("target", "duration_s", "fragment"),
    [
        ([1.5, 0.0], 10.0, "joint 'base' target"),
        ([0.0, -0.6], 10.0, "joint 'elbow' target"),
        ([0.0], 1.0, "expected 2 joint values"),
        ([math.nan, 0.0], 1.0, "NaN"),
        ([0.0, math.inf], 1.0, "NaN or infinite"),
        ([0.5, 0.0], 0.0, "duration_s"),
        ([0.5, 0.0], -1.0, "duration_s"),
        ([0.5, 0.0], math.nan, "duration_s"),
        ([0.9, 0.0], 0.5, "joint 'base' peak velocity 1.800"),
    ],
)
def test_invalid_commands_are_rejected(target, duration_s, fragment) -> None:
    reasons = validate(target, duration_s)
    assert any(fragment in r for r in reasons), reasons


def test_all_violations_are_reported_together() -> None:
    reasons = validate([5.0, 5.0], duration_s=0.1)
    assert len(reasons) == 4  # two position + two velocity violations


def test_mode_scales_velocity_limit() -> None:
    # 0.4 rad in 1 s = 0.4 rad/s: fine at full speed, too fast at 25 %.
    assert validate([0.4, 0.0]) == []
    reasons = validate([0.4, 0.0], mode=OperationalMode.UNATTENDED_MONITORING)
    assert any("exceeds 0.250 rad/s" in r for r in reasons)


def test_peak_velocity_factor_tightens_check() -> None:
    assert validate([0.8, 0.0]) == []
    assert validate([0.8, 0.0], peak_velocity_factor=1.875) != []


def test_physical_unattended_motion_requires_validation() -> None:
    mode = OperationalMode.UNATTENDED_MONITORING
    reasons = validate([0.1, 0.0], mode=mode, is_physical=True)
    assert any("unattended_motion_validated" in r for r in reasons)
    assert validate([0.1, 0.0], mode=mode, is_physical=True, unattended_motion_validated=True) == []
    assert validate([0.1, 0.0], mode=mode, is_physical=False) == []


def test_guard_rejects_and_counts(guarded: SafetyGuard, mock_arm: MockRobotArm) -> None:
    with pytest.raises(CommandRejectedError) as exc:
        guarded.move_joints([1.5, 0.0], duration_s=10.0)
    assert "joint 'base'" in exc.value.reasons[0]
    assert mock_arm.get_status().state is ArmState.IDLE  # nothing reached the backend
    assert guarded.get_telemetry().commands_rejected == 1
    assert guarded.get_telemetry().commands_accepted == 0


def test_guard_passes_valid_commands(guarded: SafetyGuard) -> None:
    guarded.move_joints([0.5, 0.5], duration_s=1.0)
    guarded.wait_until_idle(timeout_s=2.0)
    assert guarded.get_joint_positions() == (0.5, 0.5)
    assert guarded.get_telemetry().commands_accepted == 1


def test_guard_checks_velocity_from_current_position(guarded: SafetyGuard) -> None:
    guarded.move_joints([1.0, 0.0], duration_s=2.0)
    guarded.wait_until_idle(timeout_s=3.0)
    # 2 rad in 2 s: average 1 rad/s, minimum-jerk peak 1.875 rad/s > 1.0
    with pytest.raises(CommandRejectedError, match=r"peak velocity 1\.875"):
        guarded.move_joints([-1.0, 0.0], duration_s=2.0)


def test_guard_requires_connection(clock) -> None:
    guard = SafetyGuard(MockRobotArm(TEST_JOINTS, clock=clock), OperationalMode.SIMULATION)
    with pytest.raises(NotConnectedError):
        guard.move_joints([0.0, 0.0], duration_s=1.0)


class _BrokenStopArm(MockRobotArm):
    def stop(self) -> None:
        raise RuntimeError("serial port gone")


def test_guard_stop_never_raises(clock) -> None:
    guard = SafetyGuard(
        _BrokenStopArm([JointLimit("j", -1, 1, 1)], clock=clock), OperationalMode.SIMULATION
    )
    guard.stop()


# -- trajectories and collisions (Milestone 2C) -------------------------------------------------


def test_guard_executes_a_valid_sampled_trajectory(guarded: SafetyGuard) -> None:
    from rcfc.robot.trajectory import SampledTrajectory

    traj = SampledTrajectory((0.0, 1.0, 2.0), ((0.0, 0.0), (0.5, 0.5), (0.5, 1.0)))
    guarded.execute_trajectory(traj)
    guarded.wait_until_idle(timeout_s=3.0)
    assert guarded.get_joint_positions() == pytest.approx((0.5, 1.0))


@pytest.mark.parametrize(
    ("positions", "fragment"),
    [
        (((0.3, 0.0), (0.5, 0.0)), "starts 0.300 rad away"),
        (((0.0, 0.0), (1.5, 0.0)), "path [0.0000, 1.5000] rad leaves"),
        (((0.0, 0.0), (0.0, -0.6)), "joint 'elbow' path"),
    ],
)
def test_guard_rejects_bad_trajectories(guarded: SafetyGuard, positions, fragment) -> None:
    from rcfc.robot.trajectory import SampledTrajectory

    with pytest.raises(CommandRejectedError) as exc:
        guarded.execute_trajectory(SampledTrajectory((0.0, 10.0), positions))
    assert any(fragment in r for r in exc.value.reasons), exc.value.reasons


def test_guard_checks_trajectory_velocity(guarded: SafetyGuard) -> None:
    from rcfc.robot.trajectory import SampledTrajectory

    traj = SampledTrajectory((0.0, 0.5, 1.0), ((0.0, 0.0), (0.1, 0.0), (0.9, 0.0)))  # 1.6 rad/s
    with pytest.raises(CommandRejectedError, match=r"peak velocity 1\.600"):
        guarded.execute_trajectory(traj)


def test_acceleration_limit_is_enforced_when_known(clock) -> None:
    joints = [JointLimit("j", -3.0, 3.0, 10.0, max_acceleration_rad_s2=1.0)]
    guard = SafetyGuard(MockRobotArm(joints, clock=clock), OperationalMode.SIMULATION)
    guard.connect()
    # 1 rad in 2 s: peak acceleration 5.774 / 4 = 1.443 rad/s^2 > 1.0
    with pytest.raises(CommandRejectedError, match=r"peak acceleration 1\.443"):
        guard.move_joints([1.0], duration_s=2.0)
    guard.move_joints([1.0], duration_s=2.5)  # 0.924 rad/s^2


def test_guard_rejects_moves_whose_path_collides(clock) -> None:
    from rcfc.config import Config
    from rcfc.robot.collision import CollisionChecker

    joints = [j.to_limit() for j in Config().robot.joints]
    arm = MockRobotArm(joints, initial_rad=(0.0, 0.0, math.pi / 2, 0.0), clock=clock)
    guard = SafetyGuard(arm, OperationalMode.SIMULATION, collision_checker=CollisionChecker())
    guard.connect()
    # The target itself is within the joint limits, but folds the arm into the table.
    with pytest.raises(CommandRejectedError, match="collision at t="):
        guard.move_joints((0.0, 1.5708, 2.95, 0.0), duration_s=3.0)
    assert arm.get_status().state is ArmState.IDLE
    guard.move_joints((0.5, 0.3, 1.2, 0.5), duration_s=3.0)  # a clear move is accepted
