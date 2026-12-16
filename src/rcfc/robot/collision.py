"""Collision checks for the RoArm-M2-S against the table, its base and itself.
Maths and validation: docs/MOTION.md.

The arm is covered by capsules (a line segment plus a radius). Two capsules collide when
the distance between their segments is less than the sum of their radii; a capsule hits
the table when its lowest point, segment z minus radius, goes below the table.

Where the capsules come from: each link's official STL mesh is cut into a few pieces
(boxes in its frame, ``Capsule.piece``), and each capsule is fitted around one piece by
``tools/fit_collision_capsules.py``. Because a capsule is convex and contains every corner
of its piece, it contains the piece's convex hull, and the pieces together cover the whole
mesh: so the check is conservative with respect to the real shapes. It may reject a pose
that would just miss, but it does not accept one that collides. ``tests/test_collision.py``
verifies the containment and compares the checker with MuJoCo (meshes needed: ``rcfc
fetch-meshes``). The camera capsules cover the placeholder camera boxes of the MJCF model.

Upper arm vs forearm: these two only move relative to each other through the elbow, so
whether they touch depends on the elbow angle alone (a one-dimensional obstacle in joint
space). The fitting tool finds the elbow angle at which the forearm, jaw or camera first
touches the upper arm, and the check is a bound on that one joint. The part of the forearm
within 6 cm of the elbow axis sits in the upper arm's fork and is excluded (that is the
joint itself).

Environment: a flat table at z = 0 (the base's bottom face), nothing else. Not checked:
the cat and any other obstacle.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rcfc.robot import kinematics as kin
from rcfc.robot.trajectory import Trajectory, peak_velocity

INF = math.inf


@dataclass(frozen=True)
class Capsule:
    name: str
    frame: str  # "base", "link1", "link2", "link3" or "gripper" (kinematics frames)
    a: tuple[float, float, float]  # segment end points in that frame
    b: tuple[float, float, float]
    radius: float
    mesh: str | None = None  # official STL file this capsule covers (part of)
    # Piece of the mesh it covers, as an axis-aligned box in its frame: (axis, lower, upper)
    # constraints; empty = the whole mesh.
    piece: tuple[tuple[int, float, float], ...] = ()


# Fitted by tools/fit_collision_capsules.py (official meshes, roarm_ws @ 40dbd84).
# BEGIN FITTED CAPSULES
CAPSULES = (
    Capsule(
        "base_foot_left",
        "base",
        (-0.0388, 0.0198, 0.018),
        (0.0416, 0.0201, 0.0185),
        0.0278,
        "base_link.stl",
        (
            (2, -INF, 0.037),
            (1, 0.0, INF),
        ),
    ),
    Capsule(
        "base_foot_right",
        "base",
        (-0.0388, -0.0198, 0.018),
        (0.0416, -0.02, 0.0183),
        0.0278,
        "base_link.stl",
        (
            (2, -INF, 0.037),
            (1, -INF, 0.0),
        ),
    ),
    Capsule(
        "base_column",
        "base",
        (0.0046, -0.0, 0.0629),
        (0.0378, 0.0, 0.0622),
        0.0298,
        "base_link.stl",
        ((2, 0.037, INF),),
    ),
    Capsule(
        "shoulder", "link1", (-0.0, -0.0268, -0.0196), (-0.0, 0.0268, -0.0196), 0.0339, "link1.stl"
    ),
    Capsule(
        "upper_arm_root",
        "link2",
        (0.0182, -0.002, 0.0336),
        (0.0182, -0.002, -0.0338),
        0.0295,
        "link2.stl",
        ((0, -INF, 0.045),),
    ),
    Capsule(
        "upper_arm",
        "link2",
        (0.0472, 0.0, -0.0001),
        (0.2028, 0.0, -0.0001),
        0.0216,
        "link2.stl",
        ((0, 0.045, 0.205),),
    ),
    Capsule(
        "upper_arm_tip",
        "link2",
        (0.2424, 0.0246, -0.0),
        (0.2224, -0.0, -0.0002),
        0.0277,
        "link2.stl",
        ((0, 0.205, INF),),
    ),
    Capsule(
        "forearm_hub",
        "link3",
        (-0.0006, 0.0027, -0.0008),
        (-0.0032, -0.0408, -0.0011),
        0.023,
        "link3.stl",
        ((1, -0.06, INF),),
    ),
    Capsule(
        "forearm",
        "link3",
        (0.0008, -0.0804, -0.0009),
        (0.0017, -0.2112, 0.0001),
        0.0241,
        "link3.stl",
        ((1, -0.215, -0.06),),
    ),
    Capsule(
        "fixed_jaw",
        "link3",
        (-0.009, -0.2323, 0.0083),
        (0.0118, -0.2321, 0.0084),
        0.0282,
        "link3.stl",
        ((1, -0.25, -0.215),),
    ),
    Capsule(
        "fixed_jaw_tip",
        "link3",
        (0.0017, -0.2532, 0.0168),
        (0.0014, -0.2662, 0.0147),
        0.0187,
        "link3.stl",
        ((1, -INF, -0.25),),
    ),
    Capsule(
        "jaw_hub",
        "gripper",
        (0.0048, 0.0022, 0.0175),
        (0.0048, 0.0022, -0.019),
        0.0159,
        "gripper_link.stl",
        ((0, -INF, 0.015),),
    ),
    Capsule(
        "jaw_mid",
        "gripper",
        (0.0258, 0.0022, -0.0175),
        (0.0258, 0.0022, 0.0158),
        0.0165,
        "gripper_link.stl",
        ((0, 0.015, 0.04),),
    ),
    Capsule(
        "jaw_blade",
        "gripper",
        (0.0416, -0.0018, 0.0155),
        (0.0589, -0.0069, -0.0023),
        0.0104,
        "gripper_link.stl",
        (
            (0, 0.04, INF),
            (2, 0.0, INF),
        ),
    ),
    Capsule(
        "jaw_blade_low",
        "gripper",
        (0.0416, -0.0021, -0.0164),
        (0.06, -0.0065, 0.003),
        0.0109,
        "gripper_link.stl",
        (
            (0, 0.04, INF),
            (2, -INF, 0.0),
        ),
    ),
)
# Elbow angle at which the forearm, jaw or camera first touches the upper arm (convex
# hulls of the mesh pieces), and a lower bound on how fast that gap closes near it.
ELBOW_FOLD_CONTACT_RAD = 3.114
FOLD_CLOSING_RATE_M_PER_RAD = 0.056
# END FITTED CAPSULES

# Wrist camera housing and riser (bracket), link3 frame: they contain the placeholder
# boxes wrist_camera_housing and wrist_camera_riser of the MJCF model.
CAMERA_CAPSULES = (
    Capsule("camera_housing", "link3", (-0.055, -0.2, -0.0077), (-0.055, -0.2, 0.0198), 0.0195),
    Capsule("camera_riser", "link3", (-0.0419, -0.2, 0.006), (-0.0161, -0.2, 0.006), 0.0116),
)
ALL_CAPSULES = CAPSULES + CAMERA_CAPSULES

# Groups. STATIC: the base and link1 (the turret on top of it), which stay at the foot of
# the arm. FOLDING: the parts that can fold onto the upper arm. MOVING: the parts that can
# reach the turret and the table.
STATIC = ("base_foot_left", "base_foot_right", "base_column", "shoulder")
UPPER_ARM = ("upper_arm_root", "upper_arm", "upper_arm_tip")
FOLDING = (
    "forearm",
    "fixed_jaw",
    "fixed_jaw_tip",
    "jaw_hub",
    "jaw_mid",
    "jaw_blade",
    "jaw_blade_low",
    "camera_housing",
    "camera_riser",
)
MOVING = ("forearm_hub", *FOLDING)
TABLE_CHECKED = (*UPPER_ARM, *MOVING)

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


def _length(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(b - a))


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
        """Every capsule in world coordinates: name -> (a, b, radius)."""
        frames = kin.forward_kinematics(q)
        gripper = float(q[3]) if len(q) > 3 else 0.0
        by_name = {
            "base": np.eye(4),
            "link1": frames.link1,
            "link2": frames.link2,
            "link3": frames.link3,
            "gripper": kin.gripper_frame((*q[:3], gripper)),
        }
        return {c.name: (*_world(c, by_name[c.frame]), c.radius) for c in ALL_CAPSULES}

    def elbow_fold_limit_rad(self) -> float:
        """Largest elbow angle that keeps ``self_margin_m`` between forearm and upper arm.

        Near contact the gap g(e) shrinks at least FOLD_CLOSING_RATE per radian, so
        g(e) >= rate * (e_contact - e), and a margin m needs e <= e_contact - m / rate."""
        return ELBOW_FOLD_CONTACT_RAD - self.self_margin_m / FOLD_CLOSING_RATE_M_PER_RAD

    def check(self, q: Sequence[float]) -> list[str]:
        """Every collision in configuration ``q``; an empty list means it is clear."""
        caps = self.world_capsules(q)
        problems = []
        for name in TABLE_CHECKED:
            a, b, radius = caps[name]
            clearance = min(a[2], b[2]) - radius
            if clearance < self.table_margin_m:
                problems.append(f"{name} {clearance * 1000:.0f} mm above the table")
        for name in MOVING:
            a, b, radius = caps[name]
            for static in STATIC:
                s_a, s_b, s_r = caps[static]
                # Broad phase: bounding spheres (centre = segment midpoint) far apart.
                reach = radius + s_r + 0.5 * (_length(a, b) + _length(s_a, s_b))
                if _length(a + b, s_a + s_b) * 0.5 - reach >= self.self_margin_m:
                    continue
                gap = segment_distance(a, b, s_a, s_b) - radius - s_r
                if gap < self.self_margin_m:
                    problems.append(f"{name} hits the base ({gap * 1000:.0f} mm)")
                    break
        if len(q) > 2 and q[2] > self.elbow_fold_limit_rad():
            problems.append(
                f"forearm folds onto the upper arm (elbow {q[2]:.3f} rad, "
                f"limit {self.elbow_fold_limit_rad():.3f})"
            )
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
