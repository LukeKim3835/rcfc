"""MockRobotArm: an idealised arm for tests and development without MuJoCo or hardware.

Motion follows the commanded trajectory exactly (minimum-jerk for ``move_joints``),
evaluated lazily from the clock: the position is a pure function of time, so tests with
``FakeClock`` are deterministic and need no threads. It is not a physics model; the MuJoCo
backend is.

The mock trusts its inputs (validation is the safety guard's job) except for basic shape
checks, and it offers ``inject_fault`` / ``inject_disconnect`` for fault-handling tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from rcfc.log import get_logger
from rcfc.robot.clock import Clock, SystemClock
from rcfc.robot.errors import (
    NotConnectedError,
    RobotBusyError,
    RobotError,
    RobotFaultError,
    WaitTimeoutError,
)
from rcfc.robot.interface import RobotArm
from rcfc.robot.trajectory import MinJerkTrajectory, Trajectory
from rcfc.robot.types import (
    ArmState,
    ArmStatus,
    Capabilities,
    Fault,
    JointLimit,
    JointState,
    JointVector,
    Telemetry,
)

log = get_logger(__name__)

_WAIT_POLL_S = 0.01
# How far a trajectory's first point may be from the current position.
START_TOLERANCE_RAD = 0.05


@dataclass(frozen=True)
class _Motion:
    trajectory: Trajectory
    start_s: float

    def position_at(self, t: float) -> JointVector:
        return tuple(float(v) for v in self.trajectory.position_at(t - self.start_s))

    def velocity_at(self, t: float) -> JointVector:
        return tuple(float(v) for v in self.trajectory.velocity_at(t - self.start_s))

    @property
    def target_rad(self) -> JointVector:
        return tuple(float(v) for v in self.trajectory.end)

    def done_at(self, t: float) -> bool:
        return t >= self.start_s + self.trajectory.duration_s


class MockRobotArm(RobotArm):
    def __init__(
        self,
        joints: Sequence[JointLimit],
        initial_rad: Sequence[float] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._capabilities = Capabilities(
            backend="mock", joints=tuple(joints), is_physical=False, has_velocity_feedback=True
        )
        n = self._capabilities.num_joints
        initial = tuple(float(x) for x in (initial_rad or [0.0] * n))
        if len(initial) != n:
            raise ValueError(f"initial_rad has {len(initial)} values, expected {n}")
        self._clock = clock or SystemClock()
        self._position: JointVector = initial
        self._motion: _Motion | None = None
        self._connected = False
        self._fault: Fault | None = None
        self._telemetry = Telemetry()

    # -- RobotArm ---------------------------------------------------------------------

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    def connect(self) -> None:
        self._connected = True
        log.info("mock arm connected")

    def disconnect(self) -> None:
        if self._connected:
            self.stop()
        self._connected = False
        log.info("mock arm disconnected")

    def get_status(self) -> ArmStatus:
        if not self._connected:
            return ArmStatus(state=ArmState.DISCONNECTED, joint_state=None, fault=self._fault)
        now = self._update()
        velocities = self._velocities(now)
        joint_state = JointState(self._position, now, velocities)
        if self._fault is not None:
            return ArmStatus(ArmState.FAULT, joint_state, self._fault)
        if self._motion is not None:
            return ArmStatus(ArmState.MOVING, joint_state, target_rad=self._motion.target_rad)
        return ArmStatus(ArmState.IDLE, joint_state)

    def move_joints(self, target_rad: Sequence[float], duration_s: float) -> None:
        target = tuple(float(x) for x in target_rad)
        if len(target) != self._capabilities.num_joints:
            raise RobotError(f"expected {self._capabilities.num_joints} joint values")
        if not math.isfinite(duration_s) or duration_s < 0:
            raise RobotError("duration_s must be a finite, non-negative number")
        self._require_ready()
        self._start(MinJerkTrajectory(self._position, target, duration_s))

    def execute_trajectory(self, trajectory: Trajectory) -> None:
        self._require_ready()
        start = trajectory.start
        if len(start) != self._capabilities.num_joints:
            raise RobotError(f"expected {self._capabilities.num_joints} joint values")
        offset = max(abs(a - b) for a, b in zip(start, self._position, strict=True))
        if offset > START_TOLERANCE_RAD:
            raise RobotError(f"trajectory starts {offset:.3f} rad from the current position")
        self._start(trajectory)

    def _require_ready(self) -> None:
        self._require_connected()
        self._update()
        if self._fault is not None:
            raise RobotFaultError(f"arm is in fault '{self._fault.code}'")
        if self._motion is not None:
            raise RobotBusyError("a motion is already in progress")

    def _start(self, trajectory: Trajectory) -> None:
        self._motion = _Motion(trajectory, self._clock.now())
        self._telemetry = replace(
            self._telemetry, commands_accepted=self._telemetry.commands_accepted + 1
        )
        self._update()

    def wait_until_idle(self, timeout_s: float) -> None:
        deadline = self._clock.now() + timeout_s
        while True:
            status = self.get_status()
            if status.state is ArmState.FAULT:
                raise RobotFaultError(f"arm faulted: {status.fault}")
            if status.state is ArmState.DISCONNECTED:
                raise NotConnectedError("arm disconnected while waiting")
            if status.state is ArmState.IDLE:
                return
            remaining = deadline - self._clock.now()
            if remaining <= 0:
                raise WaitTimeoutError(f"motion still running after {timeout_s} s")
            self._clock.sleep(min(_WAIT_POLL_S, remaining))

    def stop(self) -> None:
        if self._connected:
            self._update()
        self._motion = None
        self._telemetry = replace(self._telemetry, stops=self._telemetry.stops + 1)
        log.info("mock arm stopped", extra={"data": {"position_rad": self._position}})

    def clear_fault(self) -> None:
        if self._fault is not None:
            log.info("fault cleared", extra={"data": {"code": self._fault.code}})
        self._fault = None

    def get_telemetry(self) -> Telemetry:
        return self._telemetry

    # -- fault injection (mock only) ---------------------------------------------------

    def inject_fault(self, code: str, message: str = "injected fault") -> None:
        """Simulate a backend-detected fault: motion stops where it is."""
        if self._connected:
            self._update()
        self._motion = None
        self._fault = Fault(code, message, self._clock.now())
        self._telemetry = replace(self._telemetry, faults=(*self._telemetry.faults, self._fault))
        log.warning("fault", extra={"data": {"code": code, "message": message}})

    def inject_disconnect(self) -> None:
        """Simulate a lost connection: motion ends where it is and is never resumed."""
        if self._connected:
            self._update()
        self._motion = None
        self._connected = False

    # -- internals -------------------------------------------------------------------------

    def _require_connected(self) -> None:
        if not self._connected:
            raise NotConnectedError("arm is not connected")

    def _update(self) -> float:
        now = self._clock.now()
        if self._motion is not None:
            self._position = self._motion.position_at(now)
            if self._motion.done_at(now):
                self._position = self._motion.target_rad
                self._motion = None
        return now

    def _velocities(self, now: float) -> JointVector:
        if self._motion is None:
            return tuple(0.0 for _ in self._position)
        return self._motion.velocity_at(now)
