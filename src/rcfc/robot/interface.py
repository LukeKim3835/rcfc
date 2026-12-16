"""The common robot interface implemented by every backend.

Contract (all backends — mock, MuJoCo, Waveshare — must behave the same way):

* **Units:** joint positions in rad, durations and timeouts in s.
* **Non-blocking motion:** ``move_joints`` validates and starts a motion, then returns.
  Use ``wait_until_idle`` to block. Only one motion at a time: a new command while
  ``MOVING`` raises ``RobotBusyError`` (call ``stop()`` first). Cartesian motion and
  trajectories are added in Milestones 2B/2C.
* **Stop:** ``stop()`` is always accepted, in any state, and never raises. It ends the
  current motion as soon as the backend can and holds the current position.
* **Faults:** in ``FAULT`` every motion command raises ``RobotFaultError``.
  ``clear_fault()`` returns to ``IDLE`` without moving. There is no automatic homing or
  automatic resumption, after a fault, a reconnection or a restart.
* **Connection:** ``connect()`` never moves the arm. ``disconnect()`` stops motion first.
* **Errors:** subclasses of ``rcfc.robot.errors.RobotError``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from rcfc.robot.errors import NotConnectedError
from rcfc.robot.types import ArmStatus, Capabilities, JointVector, Telemetry


class RobotArm(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def connect(self) -> None:
        """Open the connection. Never causes motion."""

    @abstractmethod
    def disconnect(self) -> None:
        """Stop any motion and close the connection."""

    @abstractmethod
    def get_status(self) -> ArmStatus: ...

    def get_joint_positions(self) -> JointVector:
        """Current joint positions in rad. Raises ``NotConnectedError`` if disconnected."""
        joint_state = self.get_status().joint_state
        if joint_state is None:
            raise NotConnectedError("arm is not connected")
        return joint_state.positions_rad

    @abstractmethod
    def move_joints(self, target_rad: Sequence[float], duration_s: float) -> None:
        """Start a joint-space motion to ``target_rad`` lasting ``duration_s`` seconds."""

    @abstractmethod
    def wait_until_idle(self, timeout_s: float) -> None:
        """Block until the motion ends. Raises ``WaitTimeoutError`` or ``RobotFaultError``."""

    @abstractmethod
    def stop(self) -> None:
        """Stop now and hold position. Always accepted; never raises."""

    @abstractmethod
    def clear_fault(self) -> None:
        """Acknowledge a fault and return to ``IDLE``. Never moves the arm."""

    @abstractmethod
    def get_telemetry(self) -> Telemetry: ...
