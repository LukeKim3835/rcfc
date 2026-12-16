"""Plot motion profiles and a simulated Cartesian move for docs/MOTION.md.

    uv run --extra sim --with matplotlib python tools/plot_motion.py

Writes docs/images/motion.png:
(a) minimum-jerk profile s, ds/dtau, d2s/dtau2 next to linear interpolation;
(b) a straight-line TCP move planned with cartesian_line: joint references and the joints
    the MuJoCo model actually followed (simulated, assumed servo gains);
(c) the TCP path projected on the y-z plane: planned line vs simulated path.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rcfc.config import Config
from rcfc.robot import kinematics as kin
from rcfc.robot import trajectory as tr
from rcfc.robot.clock import FakeClock
from rcfc.sim.arm import MuJoCoRobotArm

OUT = Path(__file__).resolve().parents[1] / "docs/images/motion.png"
LIMITS = [j.to_limit() for j in Config().robot.joints]
INIT = (0.0, 0.0, math.pi / 2, 0.0)
TARGET = (0.30, 0.15, 0.15)
DURATION = 2.0


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    tau = np.linspace(0, 1, 201)
    prof = np.array([tr.min_jerk(t) for t in tau])
    ax = axes[0]
    ax.plot(tau, prof[:, 0], label="s (position)")
    ax.plot(tau, prof[:, 1], label="ds/dτ (velocity), peak 1.875")
    ax.plot(tau, prof[:, 2], label="d²s/dτ² (acceleration), peak ±5.77")
    ax.plot(tau, tau, "k:", label="linear: s = τ (velocity jumps 0→1→0)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("(a) Minimum-jerk profile, normalised")
    ax.set_xlabel("τ = t / T")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    traj = tr.cartesian_line(INIT, TARGET, DURATION, LIMITS)
    clock = FakeClock()
    arm = MuJoCoRobotArm(LIMITS, initial_rad=INIT, clock=clock)
    arm.connect()
    arm.execute_trajectory(traj)
    times, sim_q, sim_tcp = [], [], []
    for _ in range(int((DURATION + 0.5) / 0.01)):
        clock.advance(0.01)
        times.append(clock.now())
        sim_q.append(arm.get_joint_positions())
        sim_tcp.append(arm.tcp_position())
    times, sim_q, sim_tcp = np.array(times), np.array(sim_q), np.array(sim_tcp)
    ref_q = np.array([traj.position_at(t) for t in times])
    ref_tcp = np.array([kin.tcp_position(q) for q in ref_q])

    ax = axes[1]
    for i, name in enumerate(("base", "shoulder", "elbow")):
        (line,) = ax.plot(times, ref_q[:, i], label=f"{name} reference")
        ax.plot(times, sim_q[:, i], "--", color=line.get_color(), label=f"{name} MuJoCo")
    ax.set_title("(b) Straight-line move: joint angles")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("rad")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(ref_tcp[:, 1], ref_tcp[:, 2], lw=4, alpha=0.4, label="planned TCP line")
    ax.plot(sim_tcp[:, 1], sim_tcp[:, 2], "--", label="simulated TCP")
    err = np.linalg.norm(sim_tcp - ref_tcp, axis=1)
    ax.set_title(f"(c) TCP path, y-z projection (max lag {err.max() * 1000:.1f} mm)")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("RCFC motion (simulation; servo gains assumed, not real-world results)")
    fig.tight_layout()
    fig.savefig(OUT, dpi=110)
    final = np.linalg.norm(sim_tcp[-1] - np.asarray(TARGET)) * 1000
    print(f"wrote {OUT}; max TCP lag {err.max() * 1000:.1f} mm, final error {final:.2f} mm")


if __name__ == "__main__":
    main()
