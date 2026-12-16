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


def test_mujoco_not_available_yet() -> None:
    config = Config(robot=RobotConfig(backend=RobotBackend.MUJOCO))
    with pytest.raises(NotImplementedError, match="2A"):
        create_robot(config)
