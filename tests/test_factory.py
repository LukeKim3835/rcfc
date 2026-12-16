import pytest

from rcfc.config import Config, OperationalMode, RobotBackend, RobotConfig
from rcfc.robot.factory import create_robot
from rcfc.robot.types import ArmState
from rcfc.safety.guard import SafetyGuard


def test_default_config_builds_guarded_mock() -> None:
    arm = create_robot(Config())
    assert isinstance(arm, SafetyGuard)
    assert arm.capabilities.backend == "mock"
    assert arm.policy.mode is OperationalMode.SIMULATION
    assert arm.get_status().state is ArmState.DISCONNECTED  # not connected automatically


@pytest.mark.sim
def test_mujoco_backend_is_guarded_and_not_connected() -> None:
    pytest.importorskip("mujoco")
    arm = create_robot(Config(robot=RobotConfig(backend=RobotBackend.MUJOCO)))
    assert isinstance(arm, SafetyGuard)
    assert arm.capabilities.backend == "mujoco"
    assert not arm.capabilities.is_physical
    assert arm.get_status().state is ArmState.DISCONNECTED
