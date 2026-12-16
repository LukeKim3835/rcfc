"""SafetyGuard: wraps any RobotArm so that every command is validated first.

Application code only ever receives a guarded arm (see ``rcfc.robot.factory``). The guard
implements the same interface, so callers can't tell the difference, and cannot bypass it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from rcfc.config import OperationalMode
from rcfc.log import get_logger
from rcfc.robot.errors import CommandRejectedError
from rcfc.robot.interface import RobotArm
from rcfc.robot.types import ArmStatus, Capabilities, Telemetry
from rcfc.safety.modes import ModePolicy, policy_for
from rcfc.safety.validation import validate_joint_command

log = get_logger(__name__)


class SafetyGuard(RobotArm):
    def __init__(
        self,
        arm: RobotArm,
        mode: OperationalMode,
        *,
        unattended_motion_validated: bool = False,
    ) -> None:
        self._arm = arm
        self._policy = policy_for(mode)
        self._unattended_motion_validated = unattended_motion_validated
        self._rejected = 0

    @property
    def policy(self) -> ModePolicy:
        return self._policy

    @property
    def capabilities(self) -> Capabilities:
        return self._arm.capabilities

    def connect(self) -> None:
        self._arm.connect()

    def disconnect(self) -> None:
        self._arm.disconnect()

    def get_status(self) -> ArmStatus:
        return self._arm.get_status()

    def move_joints(self, target_rad: Sequence[float], duration_s: float) -> None:
        current = self._arm.get_joint_positions()  # raises NotConnectedError
        target = tuple(target_rad)
        reasons = validate_joint_command(
            current_rad=current,
            target_rad=target,
            duration_s=duration_s,
            joints=self.capabilities.joints,
            policy=self._policy,
            is_physical=self.capabilities.is_physical,
            unattended_motion_validated=self._unattended_motion_validated,
        )
        if reasons:
            self._rejected += 1
            log.warning(
                "command rejected",
                extra={
                    "data": {"target_rad": target, "duration_s": duration_s, "reasons": reasons}
                },
            )
            raise CommandRejectedError(reasons)
        self._arm.move_joints(target, duration_s)

    def wait_until_idle(self, timeout_s: float) -> None:
        self._arm.wait_until_idle(timeout_s)

    def stop(self) -> None:
        try:
            self._arm.stop()
        except Exception:  # stop() must never raise to the caller
            log.exception("backend stop() raised")

    def clear_fault(self) -> None:
        self._arm.clear_fault()

    def get_telemetry(self) -> Telemetry:
        inner = self._arm.get_telemetry()
        return replace(inner, commands_rejected=inner.commands_rejected + self._rejected)
