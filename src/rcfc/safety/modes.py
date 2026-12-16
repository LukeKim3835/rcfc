"""What each operational mode allows. See docs/SAFETY.md for the rationale.

Velocity scales are fractions of each joint's configured ``max_velocity_rad_s``. They are
policy choices, not hardware facts, and are revisited after measurements in Milestone 5.
"""

from __future__ import annotations

from dataclasses import dataclass

from rcfc.config import OperationalMode


@dataclass(frozen=True)
class ModePolicy:
    mode: OperationalMode
    motion_allowed: bool
    velocity_scale: float
    play_allowed: bool
    # Physical motion in this mode needs an explicit "validated" flag in the config,
    # set only after the hardware safety checks in docs/HARDWARE.md have passed.
    physical_motion_requires_validation: bool = False


POLICIES: dict[OperationalMode, ModePolicy] = {
    OperationalMode.SIMULATION: ModePolicy(
        OperationalMode.SIMULATION, motion_allowed=True, velocity_scale=1.0, play_allowed=True
    ),
    OperationalMode.HARDWARE_TEST: ModePolicy(
        OperationalMode.HARDWARE_TEST,
        motion_allowed=True,
        velocity_scale=0.5,
        play_allowed=False,
    ),
    OperationalMode.SUPERVISED_INTERACTION: ModePolicy(
        OperationalMode.SUPERVISED_INTERACTION,
        motion_allowed=True,
        velocity_scale=0.5,
        play_allowed=True,
    ),
    # Camera aiming only (find, track, photograph); slow; no play. On the real arm only
    # after unattended motion has been validated.
    OperationalMode.UNATTENDED_MONITORING: ModePolicy(
        OperationalMode.UNATTENDED_MONITORING,
        motion_allowed=True,
        velocity_scale=0.25,
        play_allowed=False,
        physical_motion_requires_validation=True,
    ),
}


def policy_for(mode: OperationalMode) -> ModePolicy:
    return POLICIES[mode]
