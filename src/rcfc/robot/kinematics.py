"""Kinematics of the Waveshare RoArm-M2-S: frames, forward kinematics, Jacobian, IK.

Pure NumPy, no MuJoCo: the same code serves the simulator, the real arm and the planners.
The maths is explained step by step in docs/KINEMATICS.md; read that first.

Frames (all right-handed, metres and radians):

* ``base``   fixed to the arm's mounting: origin at the bottom centre of the base,
  +x forward (where the arm points at base = 0), +y left, +z up. Same as the URDF's
  ``base_link`` and the MuJoCo world frame.
* ``link1``, ``link2``, ``link3``  the frames after the base, shoulder and elbow joints,
  exactly as in the official URDF. ``link3`` is the forearm; the TCP and the wrist camera
  are rigidly attached to it, so neither depends on the gripper joint.
* ``tcp``    tool centre point, the URDF's ``hand_tcp``: at the gripper tip.
* ``camera`` optical frame of the wrist camera in the OpenCV convention: +z along the
  optical axis (looking out), +x to the right of the image, +y down the image.

Joint vectors are ``(base, shoulder, elbow, gripper)`` like everywhere else in RCFC; the
gripper value is accepted and ignored. A 3-vector ``(base, shoulder, elbow)`` also works.

Sources: joint origins from the official URDF (roarm_ws @ 40dbd84), identical to
``src/rcfc/sim/models/roarm_m2s.xml``; camera mount values are the model's placeholders.
``tests/test_kinematics.py`` checks every frame here against MuJoCo.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rcfc.robot.types import JointLimit

Matrix = np.ndarray  # 4x4 homogeneous transform or 3x3 matrix
Vector = np.ndarray

# -- elementary transforms -------------------------------------------------------------------


def rot_x(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> Matrix:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy(roll: float, pitch: float, yaw: float) -> Matrix:
    """URDF ``rpy``: rotate about fixed X, then fixed Y, then fixed Z."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def transform(rotation: Matrix, translation: Sequence[float]) -> Matrix:
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


# -- the arm, from the URDF -------------------------------------------------------------------


@dataclass(frozen=True)
class RevoluteJoint:
    """A URDF revolute joint about the child frame's z axis."""

    name: str
    origin: Matrix  # parent frame -> joint frame at q = 0

    def child_from_parent(self, q: float) -> Matrix:
        return self.origin @ transform(rot_z(q), (0.0, 0.0, 0.0))


HALF_PI = 1.5708  # the URDF writes pi/2 as 1.5708; keep it identical to the model

JOINTS = (
    RevoluteJoint("base", transform(np.eye(3), (0.0100000008759151, 0.0, 0.123059270461044))),
    RevoluteJoint("shoulder", transform(rpy(-HALF_PI, -HALF_PI, 0.0), (0.0, 0.0, 0.0))),
    RevoluteJoint(
        "elbow",
        transform(rpy(0.0, 0.0, HALF_PI), (0.236815132922094, 0.0300023995170449, 0.0)),
    ),
)

# Fixed frames on the forearm (link3).
LINK3_TO_TCP = transform(rpy(HALF_PI, 0.0, -HALF_PI), (0.002, -0.2802, 0.0))

# Wrist camera, PLACEHOLDER values (same as the MJCF): ~4 cm riser on top of the forearm
# behind the gripper, tilted 15 degrees down. In link3 the forearm points along -y and its
# top side faces -x.
CAMERA_TILT_RAD = math.radians(15.0)
CAMERA_POSITION_IN_LINK3 = (-0.055, -0.216, 0.006)


def _camera_rotation_in_link3(tilt: float) -> Matrix:
    forward = np.array([math.sin(tilt), -math.cos(tilt), 0.0])  # optical axis (+z)
    image_up = np.array([-math.cos(tilt), -math.sin(tilt), 0.0])
    image_down = -image_up
    image_right = np.cross(image_down, forward)  # right-handed: x = y cross z
    return np.column_stack([image_right, image_down, forward])


LINK3_TO_CAMERA = transform(_camera_rotation_in_link3(CAMERA_TILT_RAD), CAMERA_POSITION_IN_LINK3)

# Gripper (moving jaw) joint, URDF link3_to_gripper_link. Only collision checks use it.
GRIPPER_JOINT = RevoluteJoint(
    "gripper",
    transform(rpy(-HALF_PI, 0.0, -HALF_PI), (0.002906, -0.21599, -0.00066683)),
)


def gripper_frame(q: Sequence[float]) -> Matrix:
    """World pose of the moving jaw (needs all four joint values)."""
    if len(q) != 4:
        raise ValueError("gripper_frame needs (base, shoulder, elbow, gripper)")
    return forward_kinematics(q).link3 @ GRIPPER_JOINT.child_from_parent(float(q[3]))


# -- forward kinematics -----------------------------------------------------------------------


@dataclass(frozen=True)
class Frames:
    """World (``base``) poses of every frame for one joint configuration."""

    link1: Matrix
    link2: Matrix
    link3: Matrix
    tcp: Matrix
    camera: Matrix

    @property
    def joint_frames(self) -> tuple[Matrix, Matrix, Matrix]:
        """Frames whose z axis is the base, shoulder and elbow joint axis."""
        return (self.link1, self.link2, self.link3)


def _arm_angles(q: Sequence[float]) -> tuple[float, float, float]:
    if len(q) not in (3, 4):
        raise ValueError(f"expected 3 or 4 joint values, got {len(q)}")
    return float(q[0]), float(q[1]), float(q[2])


def forward_kinematics(q: Sequence[float]) -> Frames:
    """Chain the transforms: T_link3 = T_base->link1(b) . T_link1->link2(s) . T_link2->link3(e)."""
    t = np.eye(4)
    frames = []
    for joint, angle in zip(JOINTS, _arm_angles(q), strict=True):
        t = t @ joint.child_from_parent(angle)
        frames.append(t)
    link1, link2, link3 = frames
    return Frames(link1, link2, link3, link3 @ LINK3_TO_TCP, link3 @ LINK3_TO_CAMERA)


def tcp_position(q: Sequence[float]) -> Vector:
    return forward_kinematics(q).tcp[:3, 3].copy()


def point_on_forearm(q: Sequence[float], point_in_link3: Sequence[float]) -> Vector:
    """World position of a point fixed to the forearm, given in link3 coordinates."""
    link3 = forward_kinematics(q).link3
    return link3[:3, :3] @ np.asarray(point_in_link3, dtype=float) + link3[:3, 3]


# -- Jacobian -----------------------------------------------------------------------------------


def position_jacobian(q: Sequence[float], point_in_link3: Sequence[float] | None = None) -> Matrix:
    """3x3 matrix J with  dp/dt = J . (db/dt, ds/dt, de/dt)  for a point on the forearm.

    Geometric Jacobian of a revolute chain: column i is  w_i x (p - o_i), where w_i is the
    unit axis of joint i and o_i a point on it (both in the base frame). The default point
    is the TCP.
    """
    frames = forward_kinematics(q)
    if point_in_link3 is None:
        p = frames.tcp[:3, 3]
    else:
        p = frames.link3[:3, :3] @ np.asarray(point_in_link3, dtype=float) + frames.link3[:3, 3]
    columns = []
    for frame in frames.joint_frames:
        axis, origin = frame[:3, 2], frame[:3, 3]
        columns.append(np.cross(axis, p - origin))
    return np.column_stack(columns)


# -- analytical inverse kinematics (TCP position) ---------------------------------------------

# Planar geometry derived from the chain above (docs/KINEMATICS.md, section 4).
SHOULDER_X = 0.0100000008759151  # base axis -> shoulder axis, horizontal (m)
SHOULDER_Z = 0.123059270461044  # shoulder axis height (m)
UPPER_ALONG, UPPER_OFFSET = 0.236815132922094, 0.0300023995170449  # L2A, L2B
FORE_ALONG, FORE_OFFSET = 0.2802, 0.002  # elbow -> TCP: along the forearm, below its axis
L_UPPER = math.hypot(UPPER_ALONG, UPPER_OFFSET)
L_FORE = math.hypot(FORE_ALONG, FORE_OFFSET)
PHI_UPPER = math.atan2(UPPER_OFFSET, UPPER_ALONG)
PHI_FORE = math.atan2(FORE_OFFSET, FORE_ALONG)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def ik_tcp_analytic(target: Sequence[float]) -> list[tuple[float, float, float]]:
    """All (base, shoulder, elbow) that put the TCP at ``target``; joint limits not applied.

    Up to four solutions: base facing the target or facing away (reaching back over the
    top), each with "elbow down" and "elbow up". Empty if the target is out of reach.
    """
    x, y, z = (float(v) for v in target)
    solutions: list[tuple[float, float, float]] = []
    horizontal = math.hypot(x - SHOULDER_X, y)
    if horizontal < 1e-9:
        bases = [(0.0, 0.0)]  # on the base axis: any base angle works; pick 0
    else:
        b = math.atan2(y, x - SHOULDER_X)
        bases = [(b, horizontal), (_wrap(b + math.pi), -horizontal)]
    zp = z - SHOULDER_Z
    for b, r in bases:
        dist2 = r * r + zp * zp
        cos_delta = (dist2 - L_UPPER**2 - L_FORE**2) / (2 * L_UPPER * L_FORE)
        if abs(cos_delta) > 1.0 + 1e-12:
            continue
        cos_delta = max(-1.0, min(1.0, cos_delta))
        gamma = math.atan2(r, zp)  # direction of the target, measured from vertical
        for delta in {math.acos(cos_delta), -math.acos(cos_delta)}:
            alpha = gamma - math.atan2(L_FORE * math.sin(delta), L_UPPER + L_FORE * math.cos(delta))
            shoulder = alpha - PHI_UPPER
            elbow = alpha + delta - PHI_FORE - shoulder
            solutions.append((_wrap(b), _wrap(shoulder), _wrap(elbow)))
    return solutions


def within_limits(q: Sequence[float], limits: Sequence[JointLimit], tol: float = 1e-9) -> bool:
    return all(
        lim.lower_rad - tol <= v <= lim.upper_rad + tol for v, lim in zip(q, limits, strict=False)
    )


def ik_tcp(
    target: Sequence[float],
    limits: Sequence[JointLimit],
    current: Sequence[float] | None = None,
) -> tuple[float, float, float] | None:
    """The analytical solution within ``limits`` closest to ``current`` (or to zero)."""
    ref = np.asarray(current[:3] if current is not None else (0.0, 0.0, 0.0), dtype=float)
    valid = [q for q in ik_tcp_analytic(target) if within_limits(q, limits)]
    if not valid:
        return None
    return min(valid, key=lambda q: float(np.sum((np.asarray(q) - ref) ** 2)))


# -- numerical inverse kinematics ---------------------------------------------------------------


@dataclass(frozen=True)
class IKResult:
    q: tuple[float, float, float]
    error_m: float
    iterations: int
    converged: bool


def ik_numeric(
    target: Sequence[float],
    q0: Sequence[float],
    limits: Sequence[JointLimit] | None = None,
    point_in_link3: Sequence[float] | None = None,
    *,
    tolerance_m: float = 1e-5,
    max_iterations: int = 200,
    damping: float = 0.01,
    max_step_rad: float = 0.2,
) -> IKResult:
    """Damped least squares:  dq = J^T (J J^T + lambda^2 I)^-1 (target - p(q)), repeated.

    Works for any point on the forearm (TCP by default). Joint limits are enforced by
    clamping after each step, so near a limit it converges to the closest reachable point
    instead of failing; check ``converged``.
    """
    target_v = np.asarray(target, dtype=float)
    q = np.asarray(_arm_angles(q0), dtype=float)
    lower = np.array([lim.lower_rad for lim in limits[:3]]) if limits else None
    upper = np.array([lim.upper_rad for lim in limits[:3]]) if limits else None
    if lower is not None and upper is not None:
        q = np.clip(q, lower, upper)

    def position(qv: Vector) -> Vector:
        if point_in_link3 is None:
            return tcp_position(qv)
        return point_on_forearm(qv, point_in_link3)

    error = target_v - position(q)
    for i in range(max_iterations):
        if np.linalg.norm(error) < tolerance_m:
            return IKResult(tuple(float(v) for v in q), float(np.linalg.norm(error)), i, True)
        jac = position_jacobian(q, point_in_link3)
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(3), error)
        step = np.linalg.norm(dq)
        if step > max_step_rad:
            dq *= max_step_rad / step
        q = q + dq
        if lower is not None and upper is not None:
            q = np.clip(q, lower, upper)
        error = target_v - position(q)
    err = float(np.linalg.norm(error))
    return IKResult(tuple(float(v) for v in q), err, max_iterations, err < tolerance_m)


def camera_look_at(
    target: Sequence[float],
    distance_m: float,
    q0: Sequence[float],
    limits: Sequence[JointLimit] | None = None,
    **kwargs: float,
) -> IKResult:
    """Joint angles that put ``target`` on the camera's optical axis, ``distance_m`` away.

    Trick: the point at depth ``distance_m`` on the optical axis is fixed to the forearm,
    so "look at the target from this distance" is ordinary position IK for that virtual
    point. Three equations, three joints.
    """
    if distance_m <= 0:
        raise ValueError("distance_m must be > 0")
    virtual = LINK3_TO_CAMERA[:3, 3] + distance_m * LINK3_TO_CAMERA[:3, 2]
    return ik_numeric(target, q0, limits, point_in_link3=virtual, **kwargs)


def project_to_image(
    q: Sequence[float], point: Sequence[float], focal_px: float, center_px: tuple[float, float]
) -> tuple[float, float] | None:
    """Pinhole projection of a world point into the wrist camera (None if behind it)."""
    cam = forward_kinematics(q).camera
    p_cam = cam[:3, :3].T @ (np.asarray(point, dtype=float) - cam[:3, 3])
    if p_cam[2] <= 0:
        return None
    return (
        center_px[0] + focal_px * p_cam[0] / p_cam[2],
        center_px[1] + focal_px * p_cam[1] / p_cam[2],
    )
