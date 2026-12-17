"""Simulated visual servoing: a cat walking on the floor, the wrist camera seeing it
through a simulated detector with latency, and the arm following it with IBVS.

Nothing here is real-camera data. The "detector" projects a cat-sized box through the
wrist camera model (``rcfc.robot.kinematics``, checked against MuJoCo's camera in 2B)
and degrades it like the 3A detector: missed detections, box noise, rare false
positives, and a configurable delay between capture and result. Its defaults are
assumptions informed by the 3A evaluation, not measurements of our camera.

Latency compensation (``Compensation``):

* ``none``     use the newest detection's pixel position as if it were current;
* ``ego``      turn the detection into a floor point with the camera pose *at capture
               time* and re-project it with the current pose (removes the error caused
               by the arm's own motion during the delay);
* ``predict``  ``ego`` plus a constant-velocity filter on that floor point, predicted
               forward to now (also compensates the cat's motion).

Plants: ``KinematicPlant`` (first-order servo lag, numpy only) or ``MuJoCoPlant``
(the MJCF model's position servos, needs the ``sim`` extra).

The loop commands joint targets directly: it is a simulation experiment, not a path to
hardware. The velocity, joint-range and collision limits of ``VisualServoController``
apply; streaming commands through ``SafetyGuard`` is still to be designed (PERCEPTION.md).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np

from rcfc.perception.servo import (
    WATCH_POSE,
    CameraIntrinsics,
    ServoGains,
    VisualServoController,
    back_project,
    project,
)
from rcfc.perception.targeting import ConstantVelocityFilter, TargetSelector
from rcfc.perception.types import Detection
from rcfc.robot.types import JointLimit

# Cat stand-in: a box this size (m), standing on the floor (z = 0).
CAT_LENGTH, CAT_WIDTH, CAT_HEIGHT = 0.45, 0.20, 0.25
CAT_CENTER_Z = CAT_HEIGHT / 2


class Compensation(StrEnum):
    NONE = "none"
    EGO = "ego"
    PREDICT = "predict"


# -- the cat ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class CatMotionConfig:
    min_radius_m: float = 0.7
    max_radius_m: float = 1.4
    max_azimuth_rad: float = 1.6  # either side of straight ahead
    max_turn_rad: float = 0.9  # azimuth change per leg (keeps legs away from the robot)
    walk_speed: float = 0.3
    trot_speed: float = 0.7
    dash_speed: float = 1.5
    dash_probability: float = 0.15
    trot_probability: float = 0.35
    max_pause_s: float = 2.0
    start: tuple[float, float] = (0.9, 0.0)


def cat_path(duration_s: float, dt: float, seed: int, cfg: CatMotionConfig | None = None):
    """Seeded floor path: (N x 2 positions, N headings), sampled every ``dt``.

    The cat walks, trots or dashes in straight lines to random points in front of the
    robot and pauses in between."""
    cfg = cfg or CatMotionConfig()
    rng = np.random.default_rng(seed)
    n = round(duration_s / dt) + 1
    pos = np.zeros((n, 2))
    heading = np.zeros(n)
    p = np.array(cfg.start, dtype=float)
    h = 0.0
    i = 0
    while i < n:
        pause = int(rng.uniform(0.0, cfg.max_pause_s) / dt)
        for _ in range(pause):
            if i >= n:
                break
            pos[i], heading[i] = p, h
            i += 1
        r = rng.uniform(cfg.min_radius_m, cfg.max_radius_m)
        a_now = math.atan2(p[1], p[0])
        a = float(
            np.clip(
                a_now + rng.uniform(-cfg.max_turn_rad, cfg.max_turn_rad),
                -cfg.max_azimuth_rad,
                cfg.max_azimuth_rad,
            )
        )
        goal = np.array([r * math.cos(a), r * math.sin(a)])
        roll = rng.uniform()
        if roll < cfg.dash_probability:
            speed = cfg.dash_speed
        elif roll < cfg.dash_probability + cfg.trot_probability:
            speed = cfg.trot_speed
        else:
            speed = cfg.walk_speed
        delta = goal - p
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            continue
        h = math.atan2(delta[1], delta[0])
        steps = max(int(dist / (speed * dt)), 1)
        for k in range(1, steps + 1):
            if i >= n:
                break
            pos[i], heading[i] = p + delta * k / steps, h
            i += 1
        p = goal
    return pos, heading


def cat_corners(xy: Sequence[float], heading: float) -> np.ndarray:
    """8 x 3 corners of the cat box."""
    c, s = math.cos(heading), math.sin(heading)
    out = []
    for dx in (-CAT_LENGTH / 2, CAT_LENGTH / 2):
        for dy in (-CAT_WIDTH / 2, CAT_WIDTH / 2):
            for z in (0.0, CAT_HEIGHT):
                out.append((xy[0] + c * dx - s * dy, xy[1] + s * dx + c * dy, z))
    return np.array(out)


# -- the simulated detector -------------------------------------------------------------------


@dataclass(frozen=True)
class DetectorModel:
    """Assumed detector behaviour (defaults guided by the 3A results, not measured)."""

    latency_s: float = 0.1  # capture -> result available
    latency_jitter_s: float = 0.01  # uniform +-
    fps: float = 30.0
    detect_probability: float = 0.9  # 3A: ~0.9 of cat images found
    box_noise: float = 0.03  # std of each edge, as a fraction of box size
    false_positive_rate: float = 0.01  # per frame
    min_visible_fraction: float = 0.4  # less of the box in the image: not detected


def simulated_detections(
    q: Sequence[float],
    xy: Sequence[float],
    heading: float,
    intr: CameraIntrinsics,
    model: DetectorModel,
    rng: np.random.Generator,
) -> list[Detection]:
    out = []
    pts = [project(q, c, intr) for c in cat_corners(xy, heading)]
    if all(p is not None for p in pts):
        uv = np.array([(p[0], p[1]) for p in pts if p is not None])
        x1, y1 = uv.min(axis=0)
        x2, y2 = uv.max(axis=0)
        full = (x2 - x1) * (y2 - y1)
        cx1, cy1 = max(x1, 0.0), max(y1, 0.0)
        cx2, cy2 = min(x2, intr.width), min(y2, intr.height)
        clipped = max(cx2 - cx1, 0.0) * max(cy2 - cy1, 0.0)
        if (
            full > 0
            and clipped / full >= model.min_visible_fraction
            and rng.uniform() < model.detect_probability
        ):
            w, h = cx2 - cx1, cy2 - cy1
            n = rng.normal(0.0, model.box_noise, 4) * np.array([w, h, w, h])
            bx1, by1, bx2, by2 = cx1 + n[0], cy1 + n[1], cx2 + n[2], cy2 + n[3]
            bx1, bx2 = sorted(
                (float(np.clip(bx1, 0, intr.width)), float(np.clip(bx2, 0, intr.width)))
            )
            by1, by2 = sorted(
                (float(np.clip(by1, 0, intr.height)), float(np.clip(by2, 0, intr.height)))
            )
            out.append(Detection(bx1, by1, bx2, by2, float(rng.uniform(0.4, 0.95))))
    if rng.uniform() < model.false_positive_rate:
        w, h = rng.uniform(30, 150, 2)
        x, y = rng.uniform(0, intr.width - w), rng.uniform(0, intr.height - h)
        out.append(Detection(x, y, x + w, y + h, float(rng.uniform(0.25, 0.5))))
    return out


# -- plants -----------------------------------------------------------------------------------


class Plant(Protocol):
    def positions(self) -> np.ndarray: ...
    def command(self, target: np.ndarray) -> None: ...
    def step(self, dt: float) -> None: ...


@dataclass
class KinematicPlant:
    """Each joint follows its target with a first-order lag, capped at its speed."""

    limits: Sequence[JointLimit]
    q: np.ndarray = field(default_factory=lambda: np.array(WATCH_POSE))
    time_constant_s: float = 0.06
    _target: np.ndarray | None = field(default=None, init=False)

    def positions(self) -> np.ndarray:
        return self.q.copy()

    def command(self, target: np.ndarray) -> None:
        self._target = np.asarray(target, dtype=float).copy()

    def step(self, dt: float) -> None:
        if self._target is None:
            return
        vmax = np.array([lim.max_velocity_rad_s for lim in self.limits[:3]])
        rate = (self._target - self.q) / self.time_constant_s
        rate = np.clip(rate, -vmax, vmax)
        self.q = self.q + rate * min(dt, self.time_constant_s)


class MuJoCoPlant:
    """The MJCF arm's position servos, stepped directly (gripper held at 0)."""

    def __init__(
        self, q0: Sequence[float] = WATCH_POSE, meshes: bool | None = False, model: object = None
    ) -> None:
        import mujoco

        from rcfc.sim.model import load_model

        self._mj = mujoco
        self.model = model if model is not None else load_model(meshes=meshes)
        self.data = mujoco.MjData(self.model)
        names = ("base", "shoulder", "elbow", "gripper")
        self._qpos = [self.model.joint(n).qposadr[0] for n in names]
        self._act = [self.model.actuator(n).id for n in names]
        q = [*q0[:3], 0.0]
        self.data.qpos[self._qpos] = q
        self.data.ctrl[self._act] = q
        mujoco.mj_forward(self.model, self.data)

    def positions(self) -> np.ndarray:
        return np.array(self.data.qpos[self._qpos[:3]])

    def command(self, target: np.ndarray) -> None:
        self.data.ctrl[self._act[:3]] = target

    def step(self, dt: float) -> None:
        end = self.data.time + dt - 0.5 * self.model.opt.timestep
        while self.data.time < end:
            self._mj.mj_step(self.model, self.data)


# -- the experiment ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeConfig:
    duration_s: float = 60.0
    control_dt: float = 0.02
    compensation: Compensation = Compensation.PREDICT
    detector: DetectorModel = field(default_factory=DetectorModel)
    gains: ServoGains = field(default_factory=ServoGains)
    velocity_scale: float = 0.5  # supervised_interaction / hardware_test
    hold_s: float = 0.7  # keep servoing on the last estimate this long after a miss
    plane_z: float = CAT_CENTER_Z
    centered_radius_px: float = 64.0
    seed: int = 0
    cat: CatMotionConfig = field(default_factory=CatMotionConfig)


@dataclass
class EpisodeResult:
    config: EpisodeConfig
    time_s: np.ndarray
    q: np.ndarray  # N x 3 measured joints
    true_px: np.ndarray  # N x 2, NaN when behind the camera
    tracking: np.ndarray  # bool, the controller had a target estimate
    clamped: int
    refused: int
    lost_events: int
    intrinsics: CameraIntrinsics

    def metrics(self) -> dict[str, float]:
        intr = self.intrinsics
        u, v = self.true_px[:, 0], self.true_px[:, 1]
        in_view = np.isfinite(u) & (u >= 0) & (u <= intr.width) & (v >= 0) & (v <= intr.height)
        err = np.hypot(u - intr.cx, v - intr.cy)
        err_in = err[in_view]
        dq = np.abs(np.diff(self.q, axis=0)).sum(axis=0)
        speeds = np.abs(np.diff(self.q, axis=0)) / self.config.control_dt
        return {
            "in_view": float(in_view.mean()),
            "centered": float((in_view & (err <= self.config.centered_radius_px)).mean()),
            "rms_error_px": float(np.sqrt(np.mean(err_in**2))) if err_in.size else math.nan,
            "p95_error_px": float(np.percentile(err_in, 95)) if err_in.size else math.nan,
            "tracking": float(self.tracking.mean()),
            "lost_events": float(self.lost_events),
            "joint_travel_rad": float(dq.sum()),
            "peak_speed_rad_s": float(speeds.max()) if speeds.size else 0.0,
            "velocity_clamps": float(self.clamped),
            "collision_refusals": float(self.refused),
        }


@dataclass(frozen=True)
class StepState:
    """What happened in one control step (for viewers and plots)."""

    time_s: float
    q: np.ndarray  # measured joints at the start of the step
    cat_xy: np.ndarray
    cat_heading: float
    detection: Detection | None  # newest accepted detection (drawn where it was seen)
    detection_age_s: float | None  # how old that image is now
    feature_px: tuple[float, float] | None  # what the controller steered on
    estimate_world: np.ndarray | None  # where the controller thinks the cat is (x, y, z)
    true_px: tuple[float, float] | None  # true cat centre in the current image


class ServoEpisode:
    """One episode, advanced a control step at a time; ``run_episode`` runs it to the end."""

    def __init__(
        self,
        cfg: EpisodeConfig,
        limits: Sequence[JointLimit],
        plant: Plant | None = None,
        intrinsics: CameraIntrinsics | None = None,
    ) -> None:
        self.cfg = cfg
        self.intr = intrinsics or CameraIntrinsics()
        self.plant = plant or KinematicPlant(limits)
        self._rng = np.random.default_rng(cfg.seed + 1000)
        self.dt = cfg.control_dt
        self.n = round(cfg.duration_s / self.dt)
        self.cat_xy, self.cat_heading = cat_path(cfg.duration_s, self.dt, cfg.seed, cfg.cat)
        self.ctrl = VisualServoController(
            limits, self.intr, cfg.gains, velocity_scale=cfg.velocity_scale
        )
        self._selector = TargetSelector()
        self._filt = ConstantVelocityFilter(max_speed=3.0)
        self._q_hist = np.zeros((self.n, 3))
        self._q_cmd = self.plant.positions()
        # (deliver time, capture time, detections)
        self._pending: deque[tuple[float, float, list[Detection]]] = deque()
        self._frame_period = 1.0 / cfg.detector.fps
        self._next_frame = 0.0
        self._last: dict[str, object] | None = None  # newest accepted measurement
        self._times: list[float] = []
        self._true_px: list[tuple[float, float]] = []
        self._tracking: list[bool] = []
        self._lost_events = 0
        self._was_tracking = False  # nothing to lose before the first confirmation
        self.k = 0

    @property
    def done(self) -> bool:
        return self.k >= self.n

    def step(self) -> StepState:
        cfg, intr, dt, k = self.cfg, self.intr, self.dt, self.k
        if self.done:
            raise RuntimeError("episode finished")
        t = k * dt
        q = self.plant.positions()
        self._q_hist[k] = q
        # Camera capture.
        if t + 1e-9 >= self._next_frame:
            dets = simulated_detections(
                q, self.cat_xy[k], self.cat_heading[k], intr, cfg.detector, self._rng
            )
            jitter = self._rng.uniform(-1, 1) * cfg.detector.latency_jitter_s
            self._pending.append((t + max(cfg.detector.latency_s + jitter, 0.0), t, dets))
            self._next_frame += self._frame_period
        # Results that have arrived by now (in capture order).
        filt, selector = self._filt, self._selector
        while self._pending and self._pending[0][0] <= t + 1e-9:
            _, t_cap, dets = self._pending.popleft()
            q_cap = self._q_hist[round(t_cap / dt)]
            expected = None
            predicted = filt.predict(t_cap) if cfg.compensation is Compensation.PREDICT else None
            if predicted is not None:
                p = project(q_cap, (*predicted, cfg.plane_z), intr)
                expected = (p[0], p[1]) if p is not None else None
            det = selector.update(dets, t_cap, expected)
            if det is None:
                continue
            world = back_project(q_cap, det.center, intr, plane_z=cfg.plane_z)
            proj = project(q_cap, world, intr) if world is not None else None
            depth = proj[2] if proj is not None else 1.0
            if world is not None:
                filt.update(world[:2], t_cap)
            self._last = {"t": t_cap, "px": det.center, "depth": depth, "world": world, "det": det}
        # Feature for the controller.
        last = self._last
        feature = None
        estimate = None
        if last is not None and t - float(last["t"]) <= cfg.hold_s:  # type: ignore[arg-type]
            estimate = last["world"]
            if cfg.compensation is Compensation.NONE or last["world"] is None:
                feature = (last["px"], last["depth"])
            else:
                world = last["world"]
                if cfg.compensation is Compensation.PREDICT:
                    xy = filt.predict(t)
                    world = np.array([xy[0], xy[1], cfg.plane_z]) if xy is not None else None
                estimate = world
                p = project(q, world, intr) if world is not None else None
                if p is not None:
                    feature = ((p[0], p[1]), p[2])
        if feature is not None:
            rates = self.ctrl.joint_rates(q, feature[0], float(feature[1]))  # type: ignore[arg-type]
            self._q_cmd = self.ctrl.command(self._q_cmd, rates, dt)
        else:
            if self._was_tracking:
                self._lost_events += 1
                filt.reset()
                selector.reset()
                self._last = None
            self._q_cmd = q.copy()  # hold where we are; searching is Milestone 6
        self._was_tracking = feature is not None
        self.plant.command(self._q_cmd)
        self.plant.step(dt)
        # Ground truth for the metrics: the true cat centre in the current image.
        truth = project(q, (*self.cat_xy[k], CAT_CENTER_Z), intr)
        true_px = (truth[0], truth[1]) if truth is not None else None
        self._true_px.append(true_px if true_px is not None else (math.nan, math.nan))
        self._tracking.append(feature is not None)
        self._times.append(t)
        self.k += 1
        shown = self._last if feature is not None else None
        return StepState(
            time_s=t,
            q=q,
            cat_xy=self.cat_xy[k],
            cat_heading=float(self.cat_heading[k]),
            detection=shown["det"] if shown else None,  # type: ignore[arg-type]
            detection_age_s=t - float(shown["t"]) if shown else None,  # type: ignore[arg-type]
            feature_px=feature[0] if feature is not None else None,  # type: ignore[arg-type]
            estimate_world=None if estimate is None else np.asarray(estimate, dtype=float),
            true_px=true_px,
        )

    def result(self) -> EpisodeResult:
        k = self.k
        return EpisodeResult(
            self.cfg,
            np.array(self._times),
            self._q_hist[:k],
            np.array(self._true_px).reshape(-1, 2),
            np.array(self._tracking),
            self.ctrl.clamped,
            self.ctrl.refused,
            self._lost_events,
            self.intr,
        )


def run_episode(
    cfg: EpisodeConfig,
    limits: Sequence[JointLimit],
    plant: Plant | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> EpisodeResult:
    episode = ServoEpisode(cfg, limits, plant, intrinsics)
    while not episode.done:
        episode.step()
    return episode.result()


def config_dict(cfg: EpisodeConfig) -> dict[str, object]:
    return asdict(cfg)
