import pytest

from rcfc.robot.clock import FakeClock
from rcfc.robot.errors import (
    NotConnectedError,
    RobotBusyError,
    RobotFaultError,
    WaitTimeoutError,
)
from rcfc.robot.mock import MockRobotArm
from rcfc.robot.types import ArmState

from .conftest import TEST_JOINTS


def test_starts_disconnected_and_connect_does_not_move(clock: FakeClock) -> None:
    arm = MockRobotArm(TEST_JOINTS, initial_rad=[0.1, 0.2], clock=clock)
    assert arm.get_status().state is ArmState.DISCONNECTED
    with pytest.raises(NotConnectedError):
        arm.get_joint_positions()
    arm.connect()
    clock.advance(5.0)
    assert arm.get_status().state is ArmState.IDLE
    assert arm.get_joint_positions() == (0.1, 0.2)


def test_initial_position_length_is_checked() -> None:
    with pytest.raises(ValueError, match="expected 2"):
        MockRobotArm(TEST_JOINTS, initial_rad=[0.0])


def test_minimum_jerk_motion_follows_the_clock(mock_arm: MockRobotArm, clock: FakeClock) -> None:
    mock_arm.move_joints([1.0, -0.5], duration_s=2.0)
    status = mock_arm.get_status()
    assert status.state is ArmState.MOVING
    assert status.target_rad == (1.0, -0.5)
    assert status.joint_state is not None
    assert status.joint_state.velocities_rad_s == pytest.approx((0.0, 0.0))  # smooth start

    clock.advance(0.5)  # tau = 0.25: s = 10/64 - 15/256 + 6/1024 = 0.103515625
    assert mock_arm.get_joint_positions() == pytest.approx((0.103515625, -0.0517578125))

    clock.advance(0.5)  # halfway in time = halfway in position, at peak velocity
    assert mock_arm.get_joint_positions() == pytest.approx((0.5, -0.25))
    status = mock_arm.get_status()
    assert status.joint_state is not None
    assert status.joint_state.velocities_rad_s == pytest.approx((0.9375, -0.46875))

    clock.advance(1.0)
    assert mock_arm.get_status().state is ArmState.IDLE
    assert mock_arm.get_joint_positions() == (1.0, -0.5)


def test_move_is_non_blocking_and_wait_blocks(mock_arm: MockRobotArm, clock: FakeClock) -> None:
    mock_arm.move_joints([0.5, 0.0], duration_s=1.0)
    assert clock.now() == 0.0
    mock_arm.wait_until_idle(timeout_s=2.0)
    assert clock.now() >= 1.0
    assert mock_arm.get_joint_positions() == (0.5, 0.0)


def test_wait_times_out(mock_arm: MockRobotArm) -> None:
    mock_arm.move_joints([0.5, 0.0], duration_s=10.0)
    with pytest.raises(WaitTimeoutError):
        mock_arm.wait_until_idle(timeout_s=1.0)


def test_second_command_while_moving_is_refused(mock_arm: MockRobotArm) -> None:
    mock_arm.move_joints([0.5, 0.0], duration_s=1.0)
    with pytest.raises(RobotBusyError):
        mock_arm.move_joints([0.0, 0.0], duration_s=1.0)


def test_stop_holds_current_position(mock_arm: MockRobotArm, clock: FakeClock) -> None:
    mock_arm.move_joints([1.0, 0.0], duration_s=2.0)
    clock.advance(0.5)
    mock_arm.stop()
    clock.advance(5.0)
    assert mock_arm.get_status().state is ArmState.IDLE
    assert mock_arm.get_joint_positions() == pytest.approx((0.103515625, 0.0))  # s(0.25)
    assert mock_arm.get_telemetry().stops == 1


def test_stop_never_raises_even_when_disconnected(clock: FakeClock) -> None:
    MockRobotArm(TEST_JOINTS, clock=clock).stop()


def test_fault_stops_motion_and_blocks_commands(mock_arm: MockRobotArm, clock: FakeClock) -> None:
    mock_arm.move_joints([1.0, 0.0], duration_s=2.0)
    clock.advance(1.0)
    mock_arm.inject_fault("overload", "servo overload")
    clock.advance(5.0)

    status = mock_arm.get_status()
    assert status.state is ArmState.FAULT
    assert status.fault is not None
    assert status.fault.code == "overload"
    assert mock_arm.get_joint_positions() == pytest.approx((0.5, 0.0))
    with pytest.raises(RobotFaultError):
        mock_arm.move_joints([0.0, 0.0], duration_s=1.0)


def test_wait_reports_fault(mock_arm: MockRobotArm) -> None:
    mock_arm.move_joints([1.0, 0.0], duration_s=2.0)
    mock_arm.inject_fault("overload")
    with pytest.raises(RobotFaultError):
        mock_arm.wait_until_idle(timeout_s=5.0)


def test_clear_fault_never_moves_or_resumes(mock_arm: MockRobotArm, clock: FakeClock) -> None:
    mock_arm.move_joints([1.0, 0.0], duration_s=2.0)
    clock.advance(1.0)
    mock_arm.inject_fault("overload")
    mock_arm.clear_fault()
    clock.advance(5.0)
    assert mock_arm.get_status().state is ArmState.IDLE
    assert mock_arm.get_joint_positions() == pytest.approx((0.5, 0.0))


def test_reconnect_does_not_resume_interrupted_motion(
    mock_arm: MockRobotArm, clock: FakeClock
) -> None:
    mock_arm.move_joints([1.0, 0.0], duration_s=2.0)
    clock.advance(1.0)
    mock_arm.inject_disconnect()
    assert mock_arm.get_status().state is ArmState.DISCONNECTED
    mock_arm.connect()
    clock.advance(5.0)
    assert mock_arm.get_status().state is ArmState.IDLE
    assert mock_arm.get_joint_positions() == pytest.approx((0.5, 0.0))


def test_commands_require_connection(clock: FakeClock) -> None:
    arm = MockRobotArm(TEST_JOINTS, clock=clock)
    with pytest.raises(NotConnectedError):
        arm.move_joints([0.0, 0.0], duration_s=1.0)


def test_capabilities_expose_limits(mock_arm: MockRobotArm) -> None:
    caps = mock_arm.capabilities
    assert caps.backend == "mock"
    assert caps.is_physical is False
    assert caps.joint_names == ("base", "elbow")
    assert caps.num_joints == 2
