"""Plot the RoArm-M2-S workspace from rcfc.robot.kinematics.

    uv run --with matplotlib python tools/plot_workspace.py

Writes docs/images/workspace.png: side view (vertical plane through the arm) coloured by
manipulability, with a few arm poses drawn in, and a top view. Joint limits are the
defaults from rcfc.config (vendor values, unverified). Self-collision is not considered.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rcfc.config import Config
from rcfc.robot import kinematics as kin

OUT = Path(__file__).resolve().parents[1] / "docs/images/workspace.png"
LIMITS = [j.to_limit() for j in Config().robot.joints]


def arm_points(q: tuple[float, float, float]) -> np.ndarray:
    """Base axis, shoulder, elbow, TCP in the (r, z) plane for base = 0."""
    frames = kin.forward_kinematics(q)
    pts = [(0.0, 0.0), (0.0, kin.SHOULDER_Z)]
    pts += [(t[0, 3], t[2, 3]) for t in (frames.link2, frames.link3, frames.tcp)]
    return np.array(pts)


def main() -> None:
    sh, el = LIMITS[1], LIMITS[2]
    s_grid = np.linspace(sh.lower_rad, sh.upper_rad, 181)
    e_grid = np.linspace(el.lower_rad, el.upper_rad, 181)
    rs, zs, ws = [], [], []
    for s in s_grid:
        for e in e_grid:
            q = (0.0, s, e)
            x, _, z = kin.tcp_position(q)
            jac = kin.position_jacobian(q)
            planar = jac[[0, 2]][:, 1:]  # r and z rows, shoulder and elbow columns
            rs.append(x)
            zs.append(z)
            ws.append(abs(np.linalg.det(planar)))  # manipulability in the arm's plane
    rs, zs, ws = map(np.asarray, (rs, zs, ws))
    above = zs >= 0

    fig, (side, top) = plt.subplots(1, 2, figsize=(13, 5.8), width_ratios=[1.35, 1])
    side.scatter(rs[~above], zs[~above], s=2, c="0.85", label="below the table (z < 0)")
    sc = side.scatter(rs[above], zs[above], s=2, c=ws[above], cmap="viridis")
    fig.colorbar(sc, ax=side, label="manipulability |det J| (m²)", shrink=0.8)
    poses = {
        "init (0, 0, π/2)": (0.0, 0.0, math.pi / 2),
        "reach (0, 0.9, 1.5)": (0.0, 0.9, 1.5),
        "up (0, -0.4, 0.5)": (0.0, -0.4, 0.5),
    }
    for label, q in poses.items():
        pts = arm_points(q)
        side.plot(pts[:, 0], pts[:, 1], "-o", lw=3, ms=4, label=label)
    side.axhline(0, color="k", lw=0.8)
    side.set_title("Side view (base = 0): TCP positions over the shoulder and elbow limits")
    side.set_xlabel("x (m)")
    side.set_ylabel("z (m)")
    side.set_aspect("equal")
    side.legend(loc="lower left", fontsize=8)
    side.grid(alpha=0.3)

    r_reach = np.hypot(rs[above] - kin.SHOULDER_X, 0.0)
    r_max = float(np.max(np.abs(r_reach)))
    theta = np.linspace(-math.pi, math.pi, 361)
    top.fill(kin.SHOULDER_X + r_max * np.cos(theta), r_max * np.sin(theta), alpha=0.25)
    top.plot(0, 0, "ks")
    top.annotate("base", (0, 0), textcoords="offset points", xytext=(6, 6))
    top.set_title(f"Top view: TCP reach above the table, radius ≈ {r_max:.3f} m")
    top.set_xlabel("x (m)")
    top.set_ylabel("y (m)")
    top.set_aspect("equal")
    top.grid(alpha=0.3)
    fig.suptitle("RoArm-M2-S workspace (vendor joint limits, unverified; no self-collision)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print(f"wrote {OUT}; max horizontal reach {r_max:.3f} m above the table")


if __name__ == "__main__":
    main()
