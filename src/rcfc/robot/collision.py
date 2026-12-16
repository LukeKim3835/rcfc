"""Collision checks for the RoArm-M2-S against the table and itself. Maths: docs/MOTION.md.

The arm is covered by capsules (a line segment plus a radius). Two capsules collide when
the distance between their segments is less than the sum of their radii; a capsule hits
the table when its lowest point, segment z minus radius, goes below the table. Capsules
are sized to *contain* the bounding boxes of the official STL meshes (the same boxes as
the MuJoCo model), so the check is conservative: it may reject a pose that would just
miss, but it should not accept one that collides. ``tests/test_collision.py`` checks this
against MuJoCo.

Environment: a flat table at z = 0 (the base's bottom face), nothing else. Not checked:
upper arm vs forearm (adjacent links; the elbow limit keeps them apart), the cat, and any
other obstacle. The camera capsule is a placeholder like the camera mount itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rcfc.robot import kinematics as kin
from rcfc.robot.trajectory import Trajectory, peak_velocity


@dataclass(frozen=True)
class Capsule:
    name: str
    a: tuple[float, float, float]  # segment end points in the capsule's frame
    b: tuple[float, float, float]
    radius: float


# Static part: base housing + link1 (which turns with the base but is nearly round about the
# base axis). One vertical capsule around the base axis, in the base frame.
BASE = Capsule("base", (0.003, 0.0, 0.065), (0.003, 0.0, 0.070), 0.065)
# Upper arm, link2 frame (bounding box x -0.010..0.247, y -0.016..0.040, z -0.040..0.039).
UPPER_ARM = Capsule("upper_arm", (0.0, 0.012, 0.0), (0.2368, 0.012, 0.0), 0.049)
# Forearm with the fixed jaw, link3 frame (box x -0.016..0.020, y -0.284..0.010,
# z -0.019..0.030).
FOREARM = Capsule("forearm", (0.00225, 0.0, 0.0058), (0.00225, -0.27, 0.0058), 0.030)
# Moving jaw, gripper frame (box x -0.010..0.068, y -0.010..0.015, z -0.021..0.019).
JAW = Capsule("jaw", (0.0, 0.0028, -0.0008), (0.058, 0.0028, -0.0008), 0.024)
# Wrist camera housing and riser, link3 frame (placeholder, like the mount).
CAMERA = Capsule("camera", (-0.055, -0.200, 0.006), (-0.030, -0.200, 0.006), 0.026)

DEFAULT_TABLE_MARGIN_M = 0.01
DEFAULT_SELF_MARGIN_M = 0.005
# Paths are checked at time steps short enough that no point of the arm moves more than
# this between two checked configurations (see check_trajectory).
MAX_STEP_DISPLACEMENT_M = 0.005
# Upper bound on the distance from any joint axis to any point of the arm (TCP reach plus
# capsule radii), used to turn joint speed into point speed.
MAX_LEVER_ARM_M = 0.65


def _world(capsule: Capsule, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, p = frame[:3, :3], frame[:3, 3]
    return r @ np.asarray(capsule.a) + p, r @ np.asarray(capsule.b) + p


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Shortest distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision
    Detection, 5.1.9): minimise |(p1 + s d1) - (p2 + t d2)| over s, t in [0, 1]."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = d1 @ r
        if e <= eps:
            s, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
        else:
            b = d1 @ d2
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                s, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
            elif t > 1.0:
                s, t = float(np.clip((b - c) / a, 0.0, 1.0)), 1.0
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


@dataclass(frozen=True)
class CollisionChecker:
    table_margin_m: float = DEFAULT_TABLE_MARGIN_M
    self_margin_m: float = DEFAULT_SELF_MARGIN_M

    def world_capsules(self, q: Sequence[float]) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        frames = kin.forward_kinematics(q)
        caps = {
            "base": (*_world(BASE, np.eye(4)), BASE.radius),
            "upper_arm": (*_world(UPPER_ARM, frames.link2), UPPER_ARM.radius),
            "forearm": (*_world(FOREARM, frames.link3), FOREARM.radius),
            "camera": (*_world(CAMERA, frames.link3), CAMERA.radius),
        }
        gripper = float(q[3]) if len(q) > 3 else 0.0
        jaw = kin.gripper_frame((*q[:3], gripper))
        caps["jaw"] = (*_world(JAW, jaw), JAW.radius)
        return caps

    def check(self, q: Sequence[float]) -> list[str]:
        """Every collision in configuration ``q``; an empty list means it is clear."""
        caps = self.world_capsules(q)
        problems = []
        for name in ("upper_arm", "forearm", "jaw", "camera"):
            a, b, radius = caps[name]
            clearance = min(a[2], b[2]) - radius
            if clearance < self.table_margin_m:
                problems.append(f"{name} {clearance * 1000:.0f} mm above the table")
        base_a, base_b, base_r = caps["base"]
        for name in ("forearm", "jaw", "camera"):
            a, b, radius = caps[name]
            gap = segment_distance(a, b, base_a, base_b) - radius - base_r
            if gap < self.self_margin_m:
                problems.append(f"{name} hits the base ({gap * 1000:.0f} mm)")
        return problems

    def check_trajectory(self, trajectory: Trajectory) -> list[str]:
        """Check configurations along a trajectory; report the first collision.

        Step size: a point at distance r from a joint axis moves r |dq| per joint, so no
        point moves more than  L * sum_j |dq_j|  between checks (L = MAX_LEVER_ARM_M).
        The step keeps that under MAX_STEP_DISPLACEMENT_M, which the margins cover."""
        speed = float(np.sum(peak_velocity(trajectory)[:3])) * MAX_LEVER_ARM_M
        dt = 0.02 if speed == 0 else min(0.02, MAX_STEP_DISPLACEMENT_M / speed)
        n = max(2, int(np.ceil(trajectory.duration_s / dt)) + 1)
        for t in np.linspace(0.0, trajectory.duration_s, n):
            q = trajectory.position_at(float(t))
            problems = self.check(q)
            if problems:
                return [f"collision at t={t:.2f}s: {'; '.join(problems)}"]
        return []
