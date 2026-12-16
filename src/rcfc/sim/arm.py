"""MuJoCoRobotArm: the RoArm-M2-S MJCF model behind the common ``RobotArm`` contract.

How it works
------------
* **Servos** are MuJoCo ``<position>`` actuators: each joint is pulled towards its
  control value by a stiff spring-damper, capped at the servo's stall torque. That is a
  first approximation of a ST3215 position servo; its gains are assumed until we compare
  with the real arm (see ``models/roarm_m2s.xml``).
* **Motion** follows the same trajectory objects as the mock (minimum-jerk for
  ``move_joints``, any ``Trajectory`` for ``execute_trajectory``). At every physics step
  the actuator targets follow that reference, and the joints follow the actuators with
  some lag, as real servos do.
* **Time** comes from the injected clock, like the mock. Physics is stepped lazily: every
  call that looks at the arm first advances the simulation until simulated time catches up
  with the clock. With ``FakeClock`` the simulation is deterministic and runs as fast as
  the CPU allows; with ``SystemClock`` it runs in real time.
* **Motion end:** a motion is finished when the reference has ended and every joint is
  within ``position_tolerance_rad`` of the target and nearly still. If that does not happen
  within ``settle_timeout_s``, or a joint lags its reference by more than
  ``tracking_error_limit_rad`` (for example because it is blocked by the floor), the arm
  enters ``FAULT`` and holds its current position. Real servos report such conditions
  through load and position feedback; the equivalent checks for the Waveshare backend are
  designed in Milestone 5.

Model: ``rcfc.sim.model.load_model`` (official meshes when fetched, else bounding boxes;
``meshes=True``/``False`` forces one).

Simulation-only extras: ``model``/``data`` for viewers, ``tcp_position()``, and the same
``inject_fault``/``inject_disconnect`` as the mock for fault-handling tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import mujoco
import numpy as np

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
from rcfc.sim.model import MODEL_PATH, load_model

log = get_logger(__name__)

__all__ = ["MODEL_PATH", "MuJoCoRobotArm"]

_WAIT_POLL_S = 0.01
# While no motion is running the arm only holds still, so after a long gap between calls
# (SystemClock) we simulate at most this much and skip the rest instead of replaying it.
_MAX_IDLE_CATCH_UP_S = 1.0
_SETTLED_VELOCITY_RAD_S = 0.05


_START_TOLERANCE_RAD = 0.05


@dataclass(frozen=True)
class _Motion:
    trajectory: Trajectory
    start_s: float  # simulation time

    def reference_at(self, t: float) -> np.ndarray:
        return self.trajectory.position_at(t - self.start_s)

    @property
    def target_rad(self) -> np.ndarray:
        return self.trajectory.end

    @property
    def end_s(self) -> float:
        return self.start_s + self.trajectory.duration_s


class MuJoCoRobotArm(RobotArm):
    def __init__(
        self,
        joints: Sequence[JointLimit],
        initial_rad: Sequence[float] | None = None,
        clock: Clock | None = None,
        *,
        meshes: bool | None = None,
        position_tolerance_rad: float = 0.02,
        settle_timeout_s: float = 1.0,
        tracking_error_limit_rad: float = 0.35,
    ) -> None:
        self._capabilities = Capabilities(
            backend="mujoco", joints=tuple(joints), is_physical=False, has_velocity_feedback=True
        )
        self._model = load_model(meshes=meshes)
        self._data = mujoco.MjData(self._model)
        self._qpos_idx, self._qvel_idx, self._act_idx = self._map_joints(self._capabilities)

        n = self._capabilities.num_joints
        initial = np.array(initial_rad if initial_rad is not None else [0.0] * n, dtype=float)
        if initial.shape != (n,):
            raise ValueError(f"initial_rad has {initial.size} values, expected {n}")
        for limit, q in zip(self._capabilities.joints, initial, strict=True):
            if not limit.contains(float(q)):
                raise ValueError(f"initial position of joint '{limit.name}' is outside its limits")
        self._data.qpos[self._qpos_idx] = initial
        self._data.ctrl[self._act_idx] = initial
        mujoco.mj_forward(self._model, self._data)

        self._clock = clock or SystemClock()
        self._tolerance = position_tolerance_rad
        self._settle_timeout_s = settle_timeout_s
        self._tracking_limit = tracking_error_limit_rad
        self._time_offset = 0.0  # clock time minus simulation time
        self._motion: _Motion | None = None
        self._connected = False
        self._fault: Fault | None = None
        self._telemetry = Telemetry()

    # -- RobotArm ---------------------------------------------------------------------

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    def connect(self) -> None:
        # Re-anchor simulated time: nothing is replayed for the time spent disconnected.
        self._time_offset = self._clock.now() - self._data.time
        self._connected = True
        log.info("mujoco arm connected")

    def disconnect(self) -> None:
        if self._connected:
            self.stop()
        self._connected = False
        log.info("mujoco arm disconnected")

    def get_status(self) -> ArmStatus:
        if not self._connected:
            return ArmStatus(state=ArmState.DISCONNECTED, joint_state=None, fault=self._fault)
        now = self._update()
        joint_state = JointState(self._positions(), now, self._velocities())
        if self._fault is not None:
            return ArmStatus(ArmState.FAULT, joint_state, self._fault)
        if self._motion is not None:
            target = tuple(float(x) for x in self._motion.target_rad)
            return ArmStatus(ArmState.MOVING, joint_state, target_rad=target)
        return ArmStatus(ArmState.IDLE, joint_state)

    def move_joints(self, target_rad: Sequence[float], duration_s: float) -> None:
        self._require_ready()
        target = np.array([float(x) for x in target_rad])
        if target.shape != (self._capabilities.num_joints,):
            raise RobotError(f"expected {self._capabilities.num_joints} joint values")
        if not np.all(np.isfinite(target)):
            raise RobotError("target contains NaN or infinite values")
        if not math.isfinite(duration_s) or duration_s < 0:
            raise RobotError("duration_s must be a finite, non-negative number")
        # Start from the current actuator targets, not the measured position: the servo
        # is already holding those, so the reference starts without a jump.
        start = tuple(float(v) for v in self._data.ctrl[self._act_idx])
        self._start(MinJerkTrajectory(start, tuple(float(v) for v in target), duration_s))

    def execute_trajectory(self, trajectory: Trajectory) -> None:
        self._require_ready()
        start = trajectory.start
        if start.shape != (self._capabilities.num_joints,):
            raise RobotError(f"expected {self._capabilities.num_joints} joint values")
        offset = float(np.max(np.abs(start - self._data.ctrl[self._act_idx])))
        if offset > _START_TOLERANCE_RAD:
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
        self._motion = _Motion(trajectory, self._data.time)
        self._telemetry = replace(
            self._telemetry, commands_accepted=self._telemetry.commands_accepted + 1
        )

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
        try:
            if self._connected:
                self._update()
            self._hold_current_position()
            self._telemetry = replace(self._telemetry, stops=self._telemetry.stops + 1)
            log.info("mujoco arm stopped", extra={"data": {"position_rad": self._positions()}})
        except Exception:  # stop() must never raise
            log.exception("error while stopping the simulated arm")

    def clear_fault(self) -> None:
        if self._fault is not None:
            log.info("fault cleared", extra={"data": {"code": self._fault.code}})
        self._fault = None

    def get_telemetry(self) -> Telemetry:
        return self._telemetry

    # -- simulation-only extras ------------------------------------------------------------

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    def sync(self) -> None:
        """Advance the simulation to the current clock time (for viewers)."""
        if self._connected:
            self._update()

    def tcp_position(self) -> tuple[float, float, float]:
        """Tool-centre-point position in the world frame, in metres (from the model), after
        advancing the simulation to the current time."""
        self.sync()
        x, y, z = self._data.site("tcp").xpos
        return float(x), float(y), float(z)

    def inject_fault(self, code: str, message: str = "injected fault") -> None:
        """Simulate a backend-detected fault: motion stops and the arm holds position."""
        if self._connected:
            self._update()
        self._enter_fault(code, message)

    def inject_disconnect(self) -> None:
        """Simulate a lost connection: motion ends where it is and is never resumed."""
        if self._connected:
            self._update()
        self._hold_current_position()
        self._connected = False

    # -- internals -------------------------------------------------------------------------

    def _map_joints(self, caps: Capabilities) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qpos, qvel, act = [], [], []
        for limit in caps.joints:
            try:
                joint = self._model.joint(limit.name)
                actuator = self._model.actuator(limit.name)
            except KeyError as exc:
                raise ValueError(
                    f"joint '{limit.name}' has no joint/actuator of that name in the model"
                ) from exc
            lo, hi = joint.range
            if limit.lower_rad < lo - 1e-9 or limit.upper_rad > hi + 1e-9:
                raise ValueError(
                    f"configured limits of joint '{limit.name}' "
                    f"[{limit.lower_rad}, {limit.upper_rad}] exceed the model range [{lo}, {hi}]"
                )
            qpos.append(joint.qposadr[0])
            qvel.append(joint.dofadr[0])
            act.append(actuator.id)
        if len(caps.joints) != self._model.nu:
            raise ValueError(
                f"configuration has {len(caps.joints)} joints, the model has {self._model.nu}"
            )
        return np.array(qpos), np.array(qvel), np.array(act)

    def _require_connected(self) -> None:
        if not self._connected:
            raise NotConnectedError("arm is not connected")

    def _positions(self) -> JointVector:
        return tuple(float(x) for x in self._data.qpos[self._qpos_idx])

    def _velocities(self) -> JointVector:
        return tuple(float(x) for x in self._data.qvel[self._qvel_idx])

    def _hold_current_position(self) -> None:
        self._motion = None
        self._data.ctrl[self._act_idx] = self._data.qpos[self._qpos_idx]

    def _enter_fault(self, code: str, message: str) -> None:
        self._hold_current_position()
        self._fault = Fault(code, message, self._clock.now())
        self._telemetry = replace(self._telemetry, faults=(*self._telemetry.faults, self._fault))
        log.warning("fault", extra={"data": {"code": code, "message": message}})

    def _update(self) -> float:
        """Step physics until simulated time reaches the clock; return the clock time."""
        now = self._clock.now()
        sim_target = now - self._time_offset
        if self._motion is None and sim_target - self._data.time > _MAX_IDLE_CATCH_UP_S:
            skipped = sim_target - self._data.time - _MAX_IDLE_CATCH_UP_S
            self._time_offset += skipped
            sim_target -= skipped
        dt = self._model.opt.timestep
        while self._data.time + 0.5 * dt <= sim_target:
            self._step()
        return now

    def _step(self) -> None:
        motion = self._motion
        if motion is not None:
            self._data.ctrl[self._act_idx] = motion.reference_at(self._data.time)
        mujoco.mj_step(self._model, self._data)
        if motion is None:
            return
        q = self._data.qpos[self._qpos_idx]
        error = np.abs(q - motion.reference_at(self._data.time))
        if np.max(error) > self._tracking_limit:
            joint = self._capabilities.joint_names[int(np.argmax(error))]
            self._enter_fault(
                "tracking_error",
                f"joint '{joint}' is {np.max(error):.3f} rad behind its reference",
            )
            return
        if self._data.time < motion.end_s:
            return
        qd = self._data.qvel[self._qvel_idx]
        settled = np.max(np.abs(q - motion.target_rad)) <= self._tolerance and np.max(
            np.abs(qd)
        ) <= (_SETTLED_VELOCITY_RAD_S)
        if settled:
            self._motion = None
        elif self._data.time > motion.end_s + self._settle_timeout_s:
            self._enter_fault(
                "settle_timeout",
                f"joints did not reach the target within {self._settle_timeout_s} s",
            )
