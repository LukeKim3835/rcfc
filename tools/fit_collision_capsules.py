"""Fit the collision capsules of rcfc.robot.collision to the official STL meshes.

    uv run rcfc fetch-meshes
    uv run --extra sim --with scipy python tools/fit_collision_capsules.py [--write]

For every capsule with a mesh piece (``Capsule.mesh`` and ``Capsule.piece``), the piece's
corner points are found by clipping the mesh triangles to the piece's box, and a capsule is fitted
around them: minimise  max_i dist(p_i, segment ab) + 0.05 |b - a|  over the end points a
and b (Nelder-Mead), so the radius is as small as possible and the segment no longer
than it needs to be. The radius is the largest point distance, rounded *up* to 0.1 mm,
so every point stays inside after rounding (checked again at the end).

Then the elbow fold contact: with the per-piece convex hulls of the MuJoCo model, the gap
between the upper arm and the forearm / jaw / camera pieces is found as a function of the
elbow angle (for gripper angles across its range), and the first angle at which it
reaches zero is reported together with the smallest closing rate near it.

``--write`` replaces the block between the BEGIN/END FITTED CAPSULES markers in
src/rcfc/robot/collision.py; run ``uv run ruff format`` afterwards.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize

from rcfc.robot import collision
from rcfc.sim.meshes import clip_to_box, default_mesh_dir, read_stl
from rcfc.sim.model import load_model

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src/rcfc/robot/collision.py"


def fmt(value: float) -> str:
    return "INF" if value == math.inf else "-INF" if value == -math.inf else repr(value)


def point_segment_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * d), axis=1)


def fit_capsule(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    centre = points.mean(axis=0)
    axis = np.linalg.svd(points - centre)[2][0]
    along = (points - centre) @ axis
    x0 = np.r_[centre + along.min() * axis, centre + along.max() * axis]

    def cost(x: np.ndarray) -> float:
        a, b = x[:3], x[3:]
        return point_segment_distances(points, a, b).max() + 0.05 * np.linalg.norm(b - a)

    for _ in range(4):  # restarts help Nelder-Mead out of shallow corners
        x0 = minimize(
            cost, x0, method="Nelder-Mead", options={"maxiter": 40000, "xatol": 1e-7, "fatol": 1e-9}
        ).x
    a, b = np.round(x0[:3], 4), np.round(x0[3:], 4)
    radius = math.ceil((point_segment_distances(points, a, b).max() + 1e-5) * 1e4) / 1e4
    return a, b, radius


def piece_points(capsule: collision.Capsule, mesh_dir: Path) -> np.ndarray:
    return clip_to_box(read_stl(mesh_dir / capsule.mesh), capsule.piece)


def geom_name(capsule: str) -> str:
    """MuJoCo geom of a capsule's piece (mesh model); the camera keeps its boxes."""
    return "wrist_" + capsule if capsule.startswith("camera_") else capsule + "_hull"


def fold_gap(model: mujoco.MjModel, data: mujoco.MjData, elbow: float, gripper: float) -> float:
    data.qpos[:] = (0.0, 0.0, elbow, gripper)
    mujoco.mj_forward(model, data)
    fromto = np.zeros(6)
    return min(
        mujoco.mj_geomDistance(
            model, data, model.geom(geom_name(u)).id, model.geom(geom_name(n)).id, 0.5, fromto
        )
        for u in collision.UPPER_ARM
        for n in collision.FOLDING
    )


def fold_contact(model: mujoco.MjModel) -> tuple[float, float]:
    data = mujoco.MjData(model)
    elbow_max = float(model.jnt_range[model.joint("elbow").id][1])
    contact = elbow_max
    for gripper in np.linspace(0.0, 1.5, 16):
        grid = np.linspace(2.0, elbow_max, 300)
        gaps = np.array([fold_gap(model, data, e, gripper) for e in grid])
        if gaps[0] <= 0:
            raise RuntimeError("upper arm and forearm already touch at elbow 2.0 rad")
        touching = np.nonzero(gaps <= 0)[0]
        if touching.size == 0:
            continue
        lo, hi = grid[touching[0] - 1], grid[touching[0]]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if fold_gap(model, data, mid, gripper) > 0 else (lo, mid)
        contact = min(contact, lo)
    window = np.linspace(contact - 0.4, contact, 81)
    rate = min(
        min(-np.diff([fold_gap(model, data, e, g) for e in window]) / np.diff(window))
        for g in np.linspace(0.0, 1.5, 4)
    )
    return contact, rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update collision.py")
    args = parser.parse_args()
    mesh_dir = default_mesh_dir()

    lines = []
    for capsule in collision.CAPSULES:
        points = piece_points(capsule, mesh_dir)
        a, b, radius = fit_capsule(points)
        worst = point_segment_distances(points, a, b).max()
        assert worst <= radius, capsule.name
        print(
            f"{capsule.name:12s} {len(points):5d} points  r = {radius * 1000:5.1f} mm  "
            f"a = {a}  b = {b}"
        )
        piece = ""
        if capsule.piece:
            bounds = ", ".join(f"({axis}, {fmt(lo)}, {fmt(hi)})" for axis, lo, hi in capsule.piece)
            piece = f", ({bounds},)"
        lines.append(
            f'    Capsule("{capsule.name}", "{capsule.frame}", {tuple(float(v) for v in a)}, '
            f'{tuple(float(v) for v in b)}, {radius}, "{capsule.mesh}"{piece}),'
        )

    contact, rate = fold_contact(load_model(meshes=True))
    rate_floor = math.floor(rate * 1000) / 1000
    contact_floor = math.floor(contact * 1000) / 1000
    print(f"elbow fold contact {contact:.4f} rad, closing rate >= {rate:.4f} m/rad")

    block = (
        "CAPSULES = (\n" + "\n".join(lines) + "\n)\n"
        "# Elbow angle at which the forearm, jaw or camera first touches the upper arm (convex\n"
        "# hulls of the mesh pieces), and a lower bound on how fast that gap closes near it.\n"
        f"ELBOW_FOLD_CONTACT_RAD = {contact_floor}\n"
        f"FOLD_CLOSING_RATE_M_PER_RAD = {rate_floor}\n"
    )
    if args.write:
        text = TARGET.read_text(encoding="utf-8")
        text = re.sub(
            r"(# BEGIN FITTED CAPSULES\n).*?(# END FITTED CAPSULES)",
            lambda m: m.group(1) + block + m.group(2),
            text,
            flags=re.S,
        )
        TARGET.write_text(text, encoding="utf-8")
        print(f"updated {TARGET}")
    else:
        print(block)


if __name__ == "__main__":
    main()
