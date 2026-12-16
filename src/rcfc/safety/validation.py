"""Pure validation of joint commands. No I/O, so every rule is easy to unit-test."""

from __future__ import annotations

import math
from collections.abc import Sequence

from rcfc.robot.types import JointLimit
from rcfc.safety.modes import ModePolicy


def validate_joint_command(
    *,
    current_rad: Sequence[float],
    target_rad: Sequence[float],
    duration_s: float,
    joints: Sequence[JointLimit],
    policy: ModePolicy,
    is_physical: bool,
    unattended_motion_validated: bool = False,
    peak_velocity_factor: float = 1.0,
) -> list[str]:
    """Return every rule the command violates; an empty list means it is accepted.

    ``peak_velocity_factor`` is the ratio of peak to average velocity of the motion
    profile: 1.0 for linear interpolation, 1.875 for a minimum-jerk profile (Milestone 2C).
    """
    reasons: list[str] = []

    if not policy.motion_allowed:
        reasons.append(f"motion is not allowed in '{policy.mode}' mode")
    if (
        is_physical
        and policy.physical_motion_requires_validation
        and not unattended_motion_validated
    ):
        reasons.append(
            f"physical motion in '{policy.mode}' mode requires "
            "robot.unattended_motion_validated = true (see docs/SAFETY.md)"
        )

    if len(target_rad) != len(joints):
        reasons.append(f"expected {len(joints)} joint values, got {len(target_rad)}")
        return reasons
    if not all(math.isfinite(x) for x in target_rad):
        reasons.append("target contains NaN or infinite values")
        return reasons
    if not math.isfinite(duration_s) or duration_s <= 0:
        reasons.append(f"duration_s must be finite and > 0, got {duration_s}")
        return reasons

    for joint, target in zip(joints, target_rad, strict=True):
        if not joint.contains(target):
            reasons.append(
                f"joint '{joint.name}' target {target:.4f} rad outside "
                f"[{joint.lower_rad:.4f}, {joint.upper_rad:.4f}]"
            )

    for joint, start, target in zip(joints, current_rad, target_rad, strict=True):
        peak = abs(target - start) / duration_s * peak_velocity_factor
        allowed = joint.max_velocity_rad_s * policy.velocity_scale
        if peak > allowed:
            reasons.append(
                f"joint '{joint.name}' peak velocity {peak:.3f} rad/s exceeds "
                f"{allowed:.3f} rad/s in '{policy.mode}' mode"
            )

    return reasons
