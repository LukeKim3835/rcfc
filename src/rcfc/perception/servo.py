"""Image-based visual servoing (IBVS): turn the cat's position in the wrist image into
joint velocities that bring it to the image centre.

Chain of derivatives (docs/PERCEPTION.md, "Visual servoing"):

    s_dot = L(x, y, Z) . v_cam        image motion of a static point (interaction matrix)
    v_cam = J_cam(q) . q_dot          camera twist, in the camera frame, from joint rates
    =>  s_dot = J_s . q_dot,  J_s = L . J_cam   (2 x 3 for our three arm joints)

The control law asks the image error ``e = s - s*`` to decay exponentially,
``e_dot = -gain . e``, so ``q_dot = -gain . J_s^+ . e`` (damped pseudo-inverse). Two
image coordinates and three joints leave one direction free; ``q_dot`` also pulls
towards a nominal posture inside that null space, so the arm does not drift.

Everything is in the OpenCV camera convention of ``rcfc.robot.kinematics`` (x right,
y down, z forward) and in SI units. Safety limits (joint range, velocity, collisions)
are applied by ``VisualServoController.command``; the result is a joint target for the
next control period.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rcfc.robot import kinematics as kin
from rcfc.robot.collision import CollisionChecker
from rcfc.robot.types import JointLimit

# The arm's standard "ready" pose: forearm level, camera 15 degrees below horizontal.
WATCH_POSE = (0.0, 0.0, math.pi / 2)


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole camera: focal length and principal point in pixels, image size."""

    width: int = 640
    height: int = 480
    focal_px: float = 240.0 / math.tan(math.radians(30.0))  # fovy 60 deg, as in the MJCF
    cx: float = 320.0
    cy: float = 240.0

    def normalized(self, u: float, v: float) -> tuple[float, float]:
        return ((u - self.cx) / self.focal_px, (v - self.cy) / self.focal_px)

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        return (self.cx + self.focal_px * x, self.cy + self.focal_px * y)

    def contains(self, u: float, v: float) -> bool:
        return 0.0 <= u <= self.width and 0.0 <= v <= self.height


def interaction_matrix(x: float, y: float, depth_m: float) -> np.ndarray:
    """2 x 6 matrix L with (x_dot, y_dot) = L . (v, w) for a static point at normalized
    image coordinates (x, y) and depth Z, camera twist (v, w) in the camera frame."""
    iz = 1.0 / depth_m
    return np.array(
        [
            [-iz, 0.0, x * iz, x * y, -(1.0 + x * x), y],
            [0.0, -iz, y * iz, 1.0 + y * y, -x * y, -x],
        ]
    )


def camera_jacobian(q: Sequence[float]) -> np.ndarray:
    """6 x 3 matrix: camera twist (v, w) in the camera frame per (base, shoulder, elbow)
    rate. Column i: v = w_i x (p_cam - o_i), w = w_i, rotated into the camera frame."""
    frames = kin.forward_kinematics(q)
    r_cam, p_cam = frames.camera[:3, :3], frames.camera[:3, 3]
    cols = []
    for frame in frames.joint_frames:
        axis, origin = frame[:3, 2], frame[:3, 3]
        cols.append(np.concatenate([r_cam.T @ np.cross(axis, p_cam - origin), r_cam.T @ axis]))
    return np.column_stack(cols)


def world_to_camera(q: Sequence[float], point: Sequence[float]) -> np.ndarray:
    cam = kin.forward_kinematics(q).camera
    return cam[:3, :3].T @ (np.asarray(point, dtype=float) - cam[:3, 3])


def project(
    q: Sequence[float], point: Sequence[float], intrinsics: CameraIntrinsics
) -> tuple[float, float, float] | None:
    """(u, v, depth) of a world point in the wrist camera, None if behind it."""
    p = world_to_camera(q, point)
    if p[2] <= 1e-6:
        return None
    u, v = intrinsics.pixel(p[0] / p[2], p[1] / p[2])
    return u, v, float(p[2])


def back_project(
    q: Sequence[float],
    pixel: tuple[float, float],
    intrinsics: CameraIntrinsics,
    *,
    plane_z: float | None = None,
    depth_m: float | None = None,
) -> np.ndarray | None:
    """World point seen at ``pixel``: on the horizontal plane z = ``plane_z`` (the floor
    the cat walks on), or at ``depth_m`` along the optical axis. None if the ray misses
    the plane (points at or above the horizon)."""
    cam = kin.forward_kinematics(q).camera
    x, y = intrinsics.normalized(*pixel)
    ray = cam[:3, :3] @ np.array([x, y, 1.0])  # world direction, unit depth
    origin = cam[:3, 3]
    if plane_z is not None:
        if ray[2] >= -1e-6:
            return None
        t = (plane_z - origin[2]) / ray[2]
        return origin + t * ray if t > 0 else None
    if depth_m is None:
        raise ValueError("give plane_z or depth_m")
    return origin + depth_m * ray


@dataclass(frozen=True)
class ServoGains:
    gain: float = 6.0  # 1/s: the image error decays as exp(-gain t); 3B experiment
    damping: float = 0.02  # damped least squares, avoids huge rates near singularities
    posture_gain: float = 0.5  # 1/s, null-space pull towards the nominal posture
    nominal: tuple[float, float, float] = WATCH_POSE
    deadband_px: float = 4.0  # ignore smaller errors (detector noise)


@dataclass
class VisualServoController:
    """IBVS with safety limits. ``command`` returns the next joint target."""

    limits: Sequence[JointLimit]
    intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics)
    gains: ServoGains = field(default_factory=ServoGains)
    velocity_scale: float = 1.0  # from the operational mode (rcfc.safety.modes)
    joint_margin_rad: float = 0.05
    checker: CollisionChecker = field(default_factory=CollisionChecker)
    # Counters, for experiments.
    clamped: int = field(default=0, init=False)
    refused: int = field(default=0, init=False)

    def joint_rates(
        self,
        q: Sequence[float],
        feature_px: tuple[float, float],
        depth_m: float,
        target_px: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Unlimited IBVS joint rates (rad/s) for the three arm joints."""
        q3 = np.asarray(q[:3], dtype=float)
        tx, ty = target_px if target_px is not None else (self.intrinsics.cx, self.intrinsics.cy)
        err_px = np.array([feature_px[0] - tx, feature_px[1] - ty])
        if float(np.linalg.norm(err_px)) < self.gains.deadband_px:
            err_px = np.zeros(2)
        x, y = self.intrinsics.normalized(*feature_px)
        js = interaction_matrix(x, y, max(depth_m, 0.05)) @ camera_jacobian(q3)
        lam2 = self.gains.damping**2
        pinv = js.T @ np.linalg.inv(js @ js.T + lam2 * np.eye(2))
        task = -self.gains.gain * pinv @ (err_px / self.intrinsics.focal_px)
        null = np.eye(3) - pinv @ js
        posture = self.gains.posture_gain * (np.asarray(self.gains.nominal) - q3)
        return task + null @ posture

    def command(self, q: Sequence[float], rates: np.ndarray, dt: float) -> np.ndarray:
        """Joint target after ``dt`` with velocity, range and collision limits applied.

        ``q`` is the previous joint target (integrating from the measured position would
        make the servo lag slow the loop down).

        Velocities are scaled down together (the direction is kept). A target outside the
        joint range is clipped to it (minus a margin). A target that collides is refused:
        the arm holds its position."""
        q3 = np.asarray(q[:3], dtype=float)
        vmax = np.array([lim.max_velocity_rad_s for lim in self.limits[:3]]) * self.velocity_scale
        ratio = float(np.max(np.abs(rates) / vmax)) if np.any(rates) else 0.0
        if ratio > 1.0:
            rates = rates / ratio
            self.clamped += 1
        target = q3 + rates * dt
        lo = np.array([lim.lower_rad for lim in self.limits[:3]]) + self.joint_margin_rad
        hi = np.array([lim.upper_rad for lim in self.limits[:3]]) - self.joint_margin_rad
        target = np.clip(target, lo, hi)
        if self.checker.check((*target, 0.0)):
            self.refused += 1
            return q3
        return target
