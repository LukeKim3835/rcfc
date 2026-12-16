"""SafetyGuard: wraps any RobotArm so that every command is validated first.

Application code only ever receives a guarded arm (see ``rcfc.robot.factory``). The guard
implements the same interface, so callers can't tell the difference, and cannot bypass it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from rcfc.config import OperationalMode
from rcfc.log import get_logger
from rcfc.robot.collision import CollisionChecker
from rcfc.robot.errors import CommandRejectedError
from rcfc.robot.interface import RobotArm
from rcfc.robot.trajectory import (
    MIN_JERK_PEAK_ACCELERATION,
    MIN_JERK_PEAK_VELOCITY,
    MinJerkTrajectory,
    Trajectory,
)
from rcfc.robot.types import ArmStatus, Capabilities, Telemetry
from rcfc.safety.modes import ModePolicy, policy_for
from rcfc.safety.validation import validate_joint_command, validate_trajectory

log = get_logger(__name__)


class SafetyGuard(RobotArm):
    def __init__(
        self,
        arm: RobotArm,
        mode: OperationalMode,
        *,
        unattended_motion_validated: bool = False,
        collision_checker: CollisionChecker | None = None,
    ) -> None:
        """``collision_checker`` is for arms whose geometry we know (the RoArm-M2-S);
        when given, every motion's path is checked against the table and the arm itself."""
        self._arm = arm
        self._collision = collision_checker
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
            peak_velocity_factor=MIN_JERK_PEAK_VELOCITY,
            peak_acceleration_factor=MIN_JERK_PEAK_ACCELERATION,
        )
        if not reasons and self._collision is not None:
            path = MinJerkTrajectory(tuple(current), target, duration_s)
            reasons = self._collision.check_trajectory(path)
        self._reject_if(reasons, {"target_rad": target, "duration_s": duration_s})
        self._arm.move_joints(target, duration_s)

    def execute_trajectory(self, trajectory: Trajectory) -> None:
        current = self._arm.get_joint_positions()  # raises NotConnectedError
        reasons = validate_trajectory(
            current_rad=current,
            trajectory=trajectory,
            joints=self.capabilities.joints,
            policy=self._policy,
            is_physical=self.capabilities.is_physical,
            unattended_motion_validated=self._unattended_motion_validated,
        )
        if not reasons and self._collision is not None:
            reasons = self._collision.check_trajectory(trajectory)
        self._reject_if(reasons, {"trajectory_duration_s": trajectory.duration_s})
        self._arm.execute_trajectory(trajectory)

    def _reject_if(self, reasons: list[str], data: dict[str, object]) -> None:
        if not reasons:
            return
        self._rejected += 1
        log.warning("command rejected", extra={"data": {**data, "reasons": reasons}})
        raise CommandRejectedError(reasons)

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
