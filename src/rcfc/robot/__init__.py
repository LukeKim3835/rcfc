"""Robot abstraction.

Common RobotArm interface, joint state, mock/MuJoCo/Waveshare backends, kinematics and
trajectories (Milestones 1B, 2B, 2C, 5). Start with ``interface.py`` for the contract.
"""

from rcfc.robot.errors import (
    CommandRejectedError,
    NotConnectedError,
    RobotBusyError,
    RobotError,
    RobotFaultError,
    WaitTimeoutError,
)
from rcfc.robot.interface import RobotArm
from rcfc.robot.types import (
    ArmState,
    ArmStatus,
    Capabilities,
    Fault,
    JointLimit,
    JointState,
    Telemetry,
)

__all__ = [
    "ArmState",
    "ArmStatus",
    "Capabilities",
    "CommandRejectedError",
    "Fault",
    "JointLimit",
    "JointState",
    "NotConnectedError",
    "RobotArm",
    "RobotBusyError",
    "RobotError",
    "RobotFaultError",
    "Telemetry",
    "WaitTimeoutError",
]
