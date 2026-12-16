"""Value types shared by every robot backend.

Conventions (see docs/ARCHITECTURE.md, "Robot interface contract"):

* Joint positions in radians, velocities in rad/s, durations and timestamps in seconds.
* Joint order is the order of ``JointLimits`` in the arm's ``Capabilities``.
* All types are immutable; joint vectors are tuples so a state can't be changed in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

JointVector = tuple[float, ...]


class ArmState(StrEnum):
    """Lifecycle state of an arm.

    ``DISCONNECTED`` → ``connect()`` → ``IDLE`` ⇄ ``MOVING``; any state → ``FAULT`` on a
    fault. ``FAULT`` is left only through an explicit ``clear_fault()``, which never moves
    the arm.
    """

    DISCONNECTED = "disconnected"
    IDLE = "idle"
    MOVING = "moving"
    FAULT = "fault"


@dataclass(frozen=True)
class JointLimit:
    """Limits of one joint. Values must come from official docs or measurement."""

    name: str
    lower_rad: float
    upper_rad: float
    max_velocity_rad_s: float
    # None = unknown and not checked. RoArm-M2-S values are still to be measured.
    max_acceleration_rad_s2: float | None = None

    def __post_init__(self) -> None:
        values = (self.lower_rad, self.upper_rad, self.max_velocity_rad_s)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"joint '{self.name}': limits must be finite")
        if self.lower_rad >= self.upper_rad:
            raise ValueError(f"joint '{self.name}': lower_rad must be < upper_rad")
        if self.max_velocity_rad_s <= 0:
            raise ValueError(f"joint '{self.name}': max_velocity_rad_s must be > 0")
        a = self.max_acceleration_rad_s2
        if a is not None and not (math.isfinite(a) and a > 0):
            raise ValueError(f"joint '{self.name}': max_acceleration_rad_s2 must be > 0")

    def contains(self, position_rad: float) -> bool:
        return self.lower_rad <= position_rad <= self.upper_rad


@dataclass(frozen=True)
class Capabilities:
    """What a backend is and what it can report. Exposes hardware limitations explicitly."""

    backend: str
    joints: tuple[JointLimit, ...]
    is_physical: bool
    has_velocity_feedback: bool = False
    has_load_feedback: bool = False

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)


@dataclass(frozen=True)
class JointState:
    """Measured (or simulated) joint positions at ``timestamp_s``."""

    positions_rad: JointVector
    timestamp_s: float
    velocities_rad_s: JointVector | None = None


@dataclass(frozen=True)
class Fault:
    """A condition that stops the arm until a person clears it."""

    code: str
    message: str
    timestamp_s: float


@dataclass(frozen=True)
class ArmStatus:
    """Snapshot returned by ``RobotArm.get_status()``."""

    state: ArmState
    joint_state: JointState | None
    fault: Fault | None = None
    # Target of the motion in progress, if any.
    target_rad: JointVector | None = None


@dataclass(frozen=True)
class Telemetry:
    """Counters for diagnostics and later evaluation."""

    commands_accepted: int = 0
    commands_rejected: int = 0
    stops: int = 0
    faults: tuple[Fault, ...] = field(default_factory=tuple)
