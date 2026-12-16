"""Pure validation of joint commands. No I/O, so every rule is easy to unit-test."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rcfc.robot.trajectory import Trajectory, peak_acceleration, peak_velocity
from rcfc.robot.types import JointLimit
from rcfc.safety.modes import ModePolicy

# A trajectory's first point may be this far from the measured position.
START_TOLERANCE_RAD = 0.05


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
    peak_acceleration_factor: float | None = None,
) -> list[str]:
    """Return every rule the command violates; an empty list means it is accepted.

    ``peak_velocity_factor`` is the ratio of peak to average velocity of the motion
    profile: 1.0 for linear interpolation, 1.875 for minimum jerk (what backends run).
    ``peak_acceleration_factor`` gives peak acceleration as factor * |delta| / T^2
    (5.774 for minimum jerk); acceleration is checked only for joints that have a limit.
    """
    reasons = _mode_reasons(policy, is_physical, unattended_motion_validated)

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
        if peak_acceleration_factor is not None and joint.max_acceleration_rad_s2:
            acc = abs(target - start) / duration_s**2 * peak_acceleration_factor
            acc_allowed = joint.max_acceleration_rad_s2 * policy.velocity_scale
            if acc > acc_allowed:
                reasons.append(
                    f"joint '{joint.name}' peak acceleration {acc:.3f} rad/s^2 exceeds "
                    f"{acc_allowed:.3f} rad/s^2 in '{policy.mode}' mode"
                )

    return reasons


def _mode_reasons(
    policy: ModePolicy, is_physical: bool, unattended_motion_validated: bool
) -> list[str]:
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
    return reasons


def validate_trajectory(
    *,
    current_rad: Sequence[float],
    trajectory: Trajectory,
    joints: Sequence[JointLimit],
    policy: ModePolicy,
    is_physical: bool,
    unattended_motion_validated: bool = False,
) -> list[str]:
    """Rules for an arbitrary trajectory, checked on its samples: it starts at the current
    position, stays within the joint limits, and respects velocity (and acceleration where
    known) limits scaled by the mode."""
    reasons = _mode_reasons(policy, is_physical, unattended_motion_validated)
    times, q = trajectory.sample()
    if q.shape[1] != len(joints):
        reasons.append(f"expected {len(joints)} joint values, got {q.shape[1]}")
        return reasons
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(times)):
        reasons.append("trajectory contains NaN or infinite values")
        return reasons
    offset = float(np.max(np.abs(q[0] - np.asarray(current_rad))))
    if offset > START_TOLERANCE_RAD:
        reasons.append(f"trajectory starts {offset:.3f} rad away from the current position")
    vel = peak_velocity(trajectory)
    acc = peak_acceleration(trajectory)
    for i, joint in enumerate(joints):
        lo, hi = float(np.min(q[:, i])), float(np.max(q[:, i]))
        if lo < joint.lower_rad or hi > joint.upper_rad:
            reasons.append(
                f"joint '{joint.name}' path [{lo:.4f}, {hi:.4f}] rad leaves "
                f"[{joint.lower_rad:.4f}, {joint.upper_rad:.4f}]"
            )
        allowed = joint.max_velocity_rad_s * policy.velocity_scale
        if vel[i] > allowed:
            reasons.append(
                f"joint '{joint.name}' peak velocity {vel[i]:.3f} rad/s exceeds "
                f"{allowed:.3f} rad/s in '{policy.mode}' mode"
            )
        if joint.max_acceleration_rad_s2:
            acc_allowed = joint.max_acceleration_rad_s2 * policy.velocity_scale
            if acc[i] > acc_allowed:
                reasons.append(
                    f"joint '{joint.name}' peak acceleration {acc[i]:.3f} rad/s^2 exceeds "
                    f"{acc_allowed:.3f} rad/s^2 in '{policy.mode}' mode"
                )
    return reasons
