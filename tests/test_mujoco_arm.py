"""MuJoCoRobotArm: same contract as the mock, plus checks of the model itself.

All tests use FakeClock, so the physics runs as fast as possible and is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("mujoco")

from rcfc.config import Config, OperationalMode, RobotBackend, RobotConfig
from rcfc.robot.clock import FakeClock
from rcfc.robot.errors import (
    CommandRejectedError,
    NotConnectedError,
    RobotBusyError,
    RobotError,
    RobotFaultError,
)
from rcfc.robot.factory import create_robot
from rcfc.robot.types import ArmState, JointLimit
from rcfc.sim.arm import MuJoCoRobotArm

pytestmark = pytest.mark.sim

JOINTS = tuple(j.to_limit() for j in Config().robot.joints)
# Firmware "init" pose: upper arm vertical, forearm horizontal, gripper closed.
INIT = (0.0, 0.0, math.pi / 2, 0.0)
TOL = 0.02  # rad, the backend's default position tolerance


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def arm(clock: FakeClock) -> Iterator[MuJoCoRobotArm]:
    a = MuJoCoRobotArm(JOINTS, initial_rad=INIT, clock=clock)
    a.connect()
    yield a
    a.disconnect()


def assert_near(actual: tuple[float, ...], expected: tuple[float, ...], tol: float = TOL) -> None:
    assert actual == pytest.approx(expected, abs=tol)


# -- model ---------------------------------------------------------------------------------


def test_model_matches_configured_joints(arm: MuJoCoRobotArm) -> None:
    assert arm.capabilities.joint_names == ("base", "shoulder", "elbow", "gripper")
    assert arm.capabilities.backend == "mujoco"
    assert not arm.capabilities.is_physical
    assert arm.model.nu == 4


def firmware_fk(base: float, shoulder: float, elbow: float) -> tuple[float, float, float]:
    """End-point position relative to the shoulder axis, in metres, as the RoArm-M2
    firmware computes it (RoArmM2_computePosbyJointRad, EEMode 0, RoArm-M2_config.h)."""
    l2a, l2b, l3a, l3b = 236.82, 30.00, 280.15, 1.73
    l2, t2 = math.hypot(l2a, l2b), math.atan2(l2b, l2a)
    l3 = math.hypot(l3a, l3b)
    r = l2 * math.sin(shoulder + t2) + l3 * math.sin(elbow + shoulder)
    z = l2 * math.cos(shoulder + t2) + l3 * math.cos(elbow + shoulder)
    return (r * math.cos(base) / 1000, r * math.sin(base) / 1000, z / 1000)


@pytest.mark.parametrize(
    "q",
    [
        INIT,
        (0.0, 0.0, 0.0, 0.0),
        (0.7, 0.4, 1.2, 0.0),
        (-1.5, -0.8, 2.5, 0.0),
        (2.5, 1.0, 0.3, 1.0),
    ],
)
def test_model_kinematics_agree_with_the_firmware(q: tuple[float, ...]) -> None:
    import mujoco

    arm = MuJoCoRobotArm(JOINTS, initial_rad=q)
    mujoco.mj_kinematics(arm.model, arm.data)
    tcp = arm.data.site("tcp").xpos
    shoulder = arm.data.site("shoulder_axis").xpos
    expected = firmware_fk(q[0], q[1], q[2])
    # The URDF's TCP and the firmware's end point differ by the 1.73 mm L3B offset.
    assert tuple(tcp - shoulder) == pytest.approx(expected, abs=0.003)


def test_joint_directions_match_the_firmware_documentation(
    arm: MuJoCoRobotArm, clock: FakeClock
) -> None:
    """json_cmd.h: base + turns left, shoulder + leans forward, elbow + moves down."""
    x0, y0, z0 = arm.tcp_position()
    arm.move_joints((0.3, 0.0, math.pi / 2, 0.0), 1.0)
    arm.wait_until_idle(3.0)
    assert arm.tcp_position()[1] > y0 + 0.05  # +y is the arm's left
    arm.move_joints((0.0, 0.3, math.pi / 2, 0.0), 1.0)
    arm.wait_until_idle(3.0)
    assert arm.tcp_position()[0] > x0 + 0.03
    arm.move_joints((0.0, 0.0, math.pi / 2 + 0.3, 0.0), 1.0)
    arm.wait_until_idle(3.0)
    assert arm.tcp_position()[2] < z0 - 0.05


# -- contract (same behaviour as the mock) ---------------------------------------------------


def test_connect_does_not_move_and_the_pose_holds_against_gravity(clock: FakeClock) -> None:
    arm = MuJoCoRobotArm(JOINTS, initial_rad=INIT, clock=clock)
    assert arm.get_status().state is ArmState.DISCONNECTED
    with pytest.raises(NotConnectedError):
        arm.get_joint_positions()
    arm.connect()
    clock.advance(5.0)
    assert arm.get_status().state is ArmState.IDLE
    assert_near(arm.get_joint_positions(), INIT, tol=0.005)


def test_move_reaches_the_target_in_about_the_requested_time(
    arm: MuJoCoRobotArm, clock: FakeClock
) -> None:
    target = (1.0, 0.5, 1.2, 0.8)
    arm.move_joints(target, duration_s=2.0)
    status = arm.get_status()
    assert status.state is ArmState.MOVING
    assert status.target_rad == target
    clock.advance(1.0)
    # Halfway through, close to the halfway point of the linear reference.
    midpoint = tuple((a + b) / 2 for a, b in zip(INIT, target, strict=True))
    assert_near(arm.get_joint_positions(), midpoint, tol=0.1)
    arm.wait_until_idle(timeout_s=3.0)
    assert clock.now() == pytest.approx(2.0, abs=0.3)  # plus a little servo settling
    assert_near(arm.get_joint_positions(), target)


def test_one_motion_at_a_time(arm: MuJoCoRobotArm) -> None:
    arm.move_joints((0.5, 0.0, 1.5, 0.0), 1.0)
    with pytest.raises(RobotBusyError):
        arm.move_joints((0.0, 0.0, 1.5, 0.0), 1.0)


def test_stop_holds_the_current_position(arm: MuJoCoRobotArm, clock: FakeClock) -> None:
    arm.move_joints((1.5, 0.0, math.pi / 2, 0.0), 2.0)
    clock.advance(1.0)
    arm.stop()
    held = arm.get_joint_positions()
    clock.advance(2.0)
    assert arm.get_status().state is ArmState.IDLE
    assert 0.4 < held[0] < 1.1
    # Stopping a moving joint takes a few milliseconds; it then stays where it stopped.
    assert_near(arm.get_joint_positions(), held, tol=0.05)
    assert arm.get_telemetry().stops == 1


def test_floor_collision_faults_and_holds(arm: MuJoCoRobotArm, clock: FakeClock) -> None:
    # Leaning forward with the elbow folded down drives the forearm into the floor.
    arm.move_joints((0.0, 1.5708, 2.95, 0.0), 1.5)
    with pytest.raises(RobotFaultError, match="tracking_error"):
        arm.wait_until_idle(timeout_s=5.0)
    status = arm.get_status()
    assert status.state is ArmState.FAULT
    assert status.fault is not None
    with pytest.raises(RobotFaultError):
        arm.move_joints(INIT, 2.0)

    held = arm.get_joint_positions()
    arm.clear_fault()  # never moves the arm
    clock.advance(1.0)
    assert arm.get_status().state is ArmState.IDLE
    assert_near(arm.get_joint_positions(), held, tol=0.05)

    arm.move_joints(INIT, 3.0)  # an explicit new command is accepted
    arm.wait_until_idle(timeout_s=5.0)
    assert_near(arm.get_joint_positions(), INIT)


def test_injected_fault_stops_motion(arm: MuJoCoRobotArm, clock: FakeClock) -> None:
    arm.move_joints((1.0, 0.0, math.pi / 2, 0.0), 2.0)
    clock.advance(1.0)
    arm.inject_fault("overload", "simulated overload")
    held = arm.get_joint_positions()
    clock.advance(2.0)
    assert arm.get_status().state is ArmState.FAULT
    assert_near(arm.get_joint_positions(), held, tol=0.05)
    assert len(arm.get_telemetry().faults) == 1


def test_motion_is_not_resumed_after_reconnect(arm: MuJoCoRobotArm, clock: FakeClock) -> None:
    arm.move_joints((1.0, 0.0, math.pi / 2, 0.0), 2.0)
    clock.advance(1.0)
    arm.inject_disconnect()
    assert arm.get_status().state is ArmState.DISCONNECTED
    clock.advance(10.0)
    arm.connect()
    position = arm.get_joint_positions()
    clock.advance(3.0)
    assert arm.get_status().state is ArmState.IDLE
    assert_near(arm.get_joint_positions(), position, tol=0.05)
    assert arm.get_joint_positions()[0] < 0.9


def test_simulation_is_deterministic() -> None:
    results = []
    for _ in range(2):
        clock = FakeClock()
        arm = MuJoCoRobotArm(JOINTS, initial_rad=INIT, clock=clock)
        arm.connect()
        arm.move_joints((0.8, 0.3, 1.0, 0.5), 1.0)
        clock.advance(0.5)
        results.append(arm.get_joint_positions())
    assert results[0] == results[1]


# -- configuration checks ----------------------------------------------------------------


def test_limits_wider_than_the_model_are_rejected() -> None:
    joints = (JointLimit("base", -4.0, 4.0, 1.0), *JOINTS[1:])
    with pytest.raises(ValueError, match="exceed the model range"):
        MuJoCoRobotArm(joints)


def test_unknown_joint_names_are_rejected() -> None:
    joints = (*JOINTS[:3], JointLimit("wrist", -1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="'wrist'"):
        MuJoCoRobotArm(joints)


def test_initial_position_must_be_within_limits() -> None:
    with pytest.raises(ValueError, match="outside its limits"):
        MuJoCoRobotArm(JOINTS, initial_rad=(0.0, 0.0, 3.1, 0.0))


def test_factory_arm_rejects_unsafe_commands_without_moving() -> None:
    clock = FakeClock()
    config = Config(mode=OperationalMode.SIMULATION, robot=RobotConfig(backend=RobotBackend.MUJOCO))
    arm = create_robot(config, clock=clock)
    arm.connect()
    start = arm.get_joint_positions()
    with pytest.raises(CommandRejectedError, match="outside"):
        arm.move_joints((0.0, 2.0, 0.0, 0.0), 2.0)
    with pytest.raises(CommandRejectedError, match="peak velocity"):
        arm.move_joints((3.0, 0.0, 0.0, 0.0), 0.5)
    clock.advance(1.0)
    assert_near(arm.get_joint_positions(), start, tol=0.01)


def _camera_pose(q: tuple[float, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    import mujoco

    arm = MuJoCoRobotArm(JOINTS, initial_rad=q)
    mujoco.mj_forward(arm.model, arm.data)
    cam = arm.data.camera("wrist_camera")
    forward = -cam.xmat.reshape(3, 3)[:, 2]  # MuJoCo cameras look along -z
    return tuple(cam.xpos), tuple(forward)


def test_wrist_camera_moves_with_the_forearm_not_the_gripper() -> None:
    closed = _camera_pose(INIT)
    opened = _camera_pose((*INIT[:3], 1.4))
    assert closed[0] == pytest.approx(opened[0], abs=1e-9)
    assert closed[1] == pytest.approx(opened[1], abs=1e-9)
    moved = _camera_pose((0.5, *INIT[1:]))
    assert moved[0] != pytest.approx(closed[0], abs=1e-3)


def test_wrist_camera_looks_along_the_forearm_and_slightly_down() -> None:
    position, forward = _camera_pose(INIT)  # forearm horizontal, pointing along +x
    tcp_x, _, tcp_z = firmware_fk(0.0, 0.0, math.pi / 2)
    assert forward[0] > 0.9  # looks forward
    assert forward[2] < 0  # tilted down
    assert position[2] > 0.123 + tcp_z  # above the forearm
    assert position[0] < 0.01 + tcp_x  # behind the tool centre point


def test_cartesian_line_is_tracked_in_simulation(arm: MuJoCoRobotArm, clock: FakeClock) -> None:
    from rcfc.robot import kinematics as kin
    from rcfc.robot.trajectory import cartesian_line

    target = (0.30, 0.15, 0.15)
    traj = cartesian_line(INIT, target, duration_s=2.0, joints=JOINTS)
    arm.execute_trajectory(traj)
    worst = 0.0
    for _ in range(20):  # follow it and measure how far the simulated TCP is off the line
        clock.advance(0.1)
        ref = kin.tcp_position(traj.position_at(clock.now()))
        worst = max(worst, float(np.linalg.norm(np.subtract(arm.tcp_position(), ref))))
    arm.wait_until_idle(timeout_s=2.0)
    assert np.subtract(arm.tcp_position(), target) == pytest.approx(np.zeros(3), abs=0.005)
    assert worst < 0.02  # servo lag in simulation, assumed gains


def test_trajectory_must_start_at_the_current_position(arm: MuJoCoRobotArm) -> None:
    from rcfc.robot.trajectory import SampledTrajectory

    with pytest.raises(RobotError, match="starts"):
        arm.execute_trajectory(SampledTrajectory((0.0, 1.0), ((0.5, 0, 1.5, 0), (0.6, 0, 1.5, 0))))


def test_mujoco_servo_plant_follows_commands() -> None:
    from rcfc.sim.servo_sim import MuJoCoPlant

    plant = MuJoCoPlant()
    start = plant.positions()
    target = start + np.array([0.2, 0.1, -0.1])
    plant.command(target)
    for _ in range(50):
        plant.step(0.02)
    np.testing.assert_allclose(plant.positions(), target, atol=0.02)


def test_servo_view_model_has_the_cat_and_marker() -> None:
    import mujoco

    from rcfc.sim.servo_sim import MuJoCoPlant
    from rcfc.sim.servo_view import view_model

    model = view_model(meshes=False)
    assert model.nmocap == 2
    assert model.body("sim_cat").mocapid[0] >= 0
    plant = MuJoCoPlant(model=model)
    plant.step(0.02)
    mujoco.mj_kinematics(plant.model, plant.data)
