from collections.abc import Iterator

import pytest

from rcfc.config import Config, OperationalMode
from rcfc.robot.clock import FakeClock
from rcfc.robot.mock import MockRobotArm
from rcfc.robot.types import JointLimit
from rcfc.safety.guard import SafetyGuard

# Test-only limits: two joints keep the arithmetic in assertions easy to follow.
TEST_JOINTS = (
    JointLimit("base", -1.0, 1.0, max_velocity_rad_s=1.0),
    JointLimit("elbow", -0.5, 2.0, max_velocity_rad_s=2.0),
)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def mock_arm(clock: FakeClock) -> Iterator[MockRobotArm]:
    arm = MockRobotArm(TEST_JOINTS, clock=clock)
    arm.connect()
    yield arm
    arm.disconnect()


@pytest.fixture
def guarded(mock_arm: MockRobotArm) -> SafetyGuard:
    return SafetyGuard(mock_arm, OperationalMode.SIMULATION)


@pytest.fixture
def default_config() -> Config:
    return Config()
