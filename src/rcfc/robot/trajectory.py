"""Joint and Cartesian trajectories. The maths is in docs/MOTION.md.

A trajectory is a function of time ``t`` in ``[0, duration_s]`` returning joint positions
(rad). Every backend executes the same objects, so simulated and real motion follow the
same reference:

* ``MinJerkTrajectory`` - point-to-point in joint space with the minimum-jerk profile
  ``s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5``: starts and ends with zero velocity and zero
  acceleration, so servos are not jerked. Used by ``RobotArm.move_joints``.
* ``SampledTrajectory`` - joint positions at given times, linearly interpolated. Used for
  everything else, e.g. ``cartesian_line`` (straight TCP line solved with IK at each sample).

Helpers choose durations that respect velocity and acceleration limits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rcfc.robot import kinematics as kin
from rcfc.robot.types import JointLimit

# Peak of ds/dtau and d2s/dtau2 for the minimum-jerk profile (docs/MOTION.md, section 2).
MIN_JERK_PEAK_VELOCITY = 1.875
MIN_JERK_PEAK_ACCELERATION = 10.0 / math.sqrt(3.0)  # 5.7735

DEFAULT_SAMPLE_DT_S = 0.02


class PlanningError(Exception):
    """A trajectory could not be planned (e.g. a point is unreachable)."""


def min_jerk(tau: float) -> tuple[float, float, float]:
    """Normalised profile s, ds/dtau, d2s/dtau2 for tau in [0, 1] (clamped)."""
    t = min(max(tau, 0.0), 1.0)
    s = t**3 * (10 - 15 * t + 6 * t**2)
    ds = 30 * t**2 * (1 - t) ** 2
    dds = 60 * t * (1 - t) * (1 - 2 * t)
    return s, ds, dds


class Trajectory:
    """Common interface. Positions as tuples so they can go straight into joint states."""

    duration_s: float

    def position_at(self, t: float) -> np.ndarray:
        raise NotImplementedError

    def velocity_at(self, t: float) -> np.ndarray:
        raise NotImplementedError

    @property
    def start(self) -> np.ndarray:
        return self.position_at(0.0)

    @property
    def end(self) -> np.ndarray:
        return self.position_at(self.duration_s)

    def sample(self, dt: float = DEFAULT_SAMPLE_DT_S) -> tuple[np.ndarray, np.ndarray]:
        """Times and positions on a regular grid that always includes both ends."""
        n = max(2, math.ceil(self.duration_s / dt) + 1)
        times = np.linspace(0.0, self.duration_s, n)
        return times, np.array([self.position_at(t) for t in times])


@dataclass(frozen=True)
class MinJerkTrajectory(Trajectory):
    start_rad: tuple[float, ...]
    target_rad: tuple[float, ...]
    duration_s: float

    def __post_init__(self) -> None:
        if len(self.start_rad) != len(self.target_rad):
            raise ValueError("start and target must have the same length")
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("duration_s must be finite and >= 0")

    def _scaled(self, t: float) -> tuple[float, float, float]:
        if self.duration_s == 0:
            return 1.0, 0.0, 0.0
        return min_jerk(t / self.duration_s)

    def position_at(self, t: float) -> np.ndarray:
        a, b = np.asarray(self.start_rad), np.asarray(self.target_rad)
        return a + self._scaled(t)[0] * (b - a)

    def velocity_at(self, t: float) -> np.ndarray:
        if self.duration_s == 0:
            return np.zeros(len(self.start_rad))
        delta = np.asarray(self.target_rad) - np.asarray(self.start_rad)
        return delta * self._scaled(t)[1] / self.duration_s

    def acceleration_at(self, t: float) -> np.ndarray:
        if self.duration_s == 0:
            return np.zeros(len(self.start_rad))
        delta = np.asarray(self.target_rad) - np.asarray(self.start_rad)
        return delta * self._scaled(t)[2] / self.duration_s**2

    @property
    def peak_velocity(self) -> np.ndarray:
        """Per joint, |delta| * 1.875 / T (at the midpoint)."""
        if self.duration_s == 0:
            return np.abs(np.asarray(self.target_rad) - np.asarray(self.start_rad)) * math.inf
        delta = np.abs(np.asarray(self.target_rad) - np.asarray(self.start_rad))
        return delta * MIN_JERK_PEAK_VELOCITY / self.duration_s

    @property
    def peak_acceleration(self) -> np.ndarray:
        """Per joint, |delta| * 5.774 / T^2 (at tau = 0.5 -/+ 0.289)."""
        delta = np.abs(np.asarray(self.target_rad) - np.asarray(self.start_rad))
        if self.duration_s == 0:
            return delta * math.inf
        return delta * MIN_JERK_PEAK_ACCELERATION / self.duration_s**2


@dataclass(frozen=True)
class SampledTrajectory(Trajectory):
    """Joint positions at increasing times (first time 0), linear in between."""

    times_s: tuple[float, ...]
    positions_rad: tuple[tuple[float, ...], ...]
    _t: np.ndarray = field(init=False, repr=False, compare=False)
    _q: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        t = np.asarray(self.times_s, dtype=float)
        q = np.asarray(self.positions_rad, dtype=float)
        if t.ndim != 1 or len(t) < 2 or q.ndim != 2 or len(q) != len(t):
            raise ValueError("need at least two samples and one position per time")
        if t[0] != 0.0 or np.any(np.diff(t) <= 0) or not np.all(np.isfinite(t)):
            raise ValueError("times must start at 0 and strictly increase")
        if not np.all(np.isfinite(q)):
            raise ValueError("positions contain NaN or infinite values")
        object.__setattr__(self, "_t", t)
        object.__setattr__(self, "_q", q)

    @property
    def duration_s(self) -> float:  # type: ignore[override]
        return float(self._t[-1])

    def _segment(self, t: float) -> tuple[int, float]:
        t = min(max(t, 0.0), self.duration_s)
        i = int(np.searchsorted(self._t, t, side="right")) - 1
        i = min(i, len(self._t) - 2)
        return i, (t - self._t[i]) / (self._t[i + 1] - self._t[i])

    def position_at(self, t: float) -> np.ndarray:
        i, u = self._segment(t)
        return self._q[i] + u * (self._q[i + 1] - self._q[i])

    def velocity_at(self, t: float) -> np.ndarray:
        if t <= 0 or t >= self.duration_s:
            return np.zeros(self._q.shape[1])
        i, _ = self._segment(t)
        return (self._q[i + 1] - self._q[i]) / (self._t[i + 1] - self._t[i])

    def sample(self, dt: float = DEFAULT_SAMPLE_DT_S) -> tuple[np.ndarray, np.ndarray]:
        return self._t.copy(), self._q.copy()


# -- durations that respect limits --------------------------------------------------------------


def min_jerk_duration(
    start: Sequence[float],
    target: Sequence[float],
    joints: Sequence[JointLimit],
    velocity_scale: float = 1.0,
    minimum_s: float = 0.0,
) -> float:
    """Shortest duration with every joint's peak velocity (and acceleration, where the joint
    has a limit) within its limit scaled by ``velocity_scale``:
    T >= 1.875 |d| / v_max  and  T >= sqrt(5.774 |d| / a_max)."""
    duration = minimum_s
    for a, b, joint in zip(start, target, joints, strict=True):
        d = abs(b - a)
        v_max = joint.max_velocity_rad_s * velocity_scale
        duration = max(duration, MIN_JERK_PEAK_VELOCITY * d / v_max)
        if joint.max_acceleration_rad_s2:
            a_max = joint.max_acceleration_rad_s2 * velocity_scale
            duration = max(duration, math.sqrt(MIN_JERK_PEAK_ACCELERATION * d / a_max))
    return duration


def peak_velocity(trajectory: Trajectory, dt: float = DEFAULT_SAMPLE_DT_S) -> np.ndarray:
    """Largest |joint velocity| per joint, from the sampled path (finite differences)."""
    if isinstance(trajectory, MinJerkTrajectory):
        return trajectory.peak_velocity
    t, q = trajectory.sample(dt)
    return np.max(np.abs(np.diff(q, axis=0) / np.diff(t)[:, None]), axis=0)


def peak_acceleration(trajectory: Trajectory, dt: float = DEFAULT_SAMPLE_DT_S) -> np.ndarray:
    """Largest |joint acceleration| per joint. For sampled paths this is a finite-difference
    estimate of the reference; a servo smooths the corners between samples."""
    if isinstance(trajectory, MinJerkTrajectory):
        return trajectory.peak_acceleration
    t, q = trajectory.sample(dt)
    if len(t) < 3:
        return np.zeros(q.shape[1])
    v = np.diff(q, axis=0) / np.diff(t)[:, None]
    tm = (t[1:] + t[:-1]) / 2
    return np.max(np.abs(np.diff(v, axis=0) / np.diff(tm)[:, None]), axis=0)


# -- Cartesian straight line -----------------------------------------------------------------


def cartesian_line(
    start_q: Sequence[float],
    target_xyz: Sequence[float],
    duration_s: float,
    joints: Sequence[JointLimit],
    dt: float = DEFAULT_SAMPLE_DT_S,
) -> SampledTrajectory:
    """Move the TCP along a straight line to ``target_xyz`` with minimum-jerk timing.

    p(t) = p0 + s(t/T) (p1 - p0); at every sample the analytical IK solution closest to
    the previous sample is chosen, so the arm never jumps between solution branches. The
    gripper (4th value, if present) stays where it is. Raises ``PlanningError`` if any
    point is unreachable within the joint limits or the branch would have to change.
    """
    if duration_s <= 0:
        raise PlanningError("duration_s must be > 0")
    q_prev = np.asarray(start_q, dtype=float)
    extra = q_prev[3:]
    p0 = kin.tcp_position(q_prev)
    p1 = np.asarray(target_xyz, dtype=float)
    n = max(2, math.ceil(duration_s / dt) + 1)
    times = np.linspace(0.0, duration_s, n)
    positions = [tuple(q_prev)]
    max_jump = 0.25  # rad between samples; more means a branch switch or a singularity
    for t in times[1:]:
        p = p0 + min_jerk(t / duration_s)[0] * (p1 - p0)
        q = kin.ik_tcp(p, joints[:3], current=q_prev[:3])
        if q is None:
            raise PlanningError(f"point {np.round(p, 4).tolist()} at t={t:.2f}s is unreachable")
        if np.max(np.abs(np.asarray(q) - q_prev[:3])) > max_jump:
            raise PlanningError(f"IK solution jumps at t={t:.2f}s (singularity or branch change)")
        q_prev = np.concatenate([q, extra])
        positions.append(tuple(float(v) for v in q_prev))
    return SampledTrajectory(tuple(float(t) for t in times), tuple(positions))
