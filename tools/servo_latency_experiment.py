"""Milestone 3B latency-injection experiment (simulation only).

Runs simulated visual-servoing episodes (rcfc.sim.servo_sim) over detection latencies,
latency-compensation methods and two controller gains, with several seeded cat paths
each, and writes:

* docs/results/3b/servo_latency.csv       one row per episode
* docs/results/3b/servo_latency_mujoco.csv  a subset re-run with the MuJoCo servo model
* docs/images/servo_latency.png             summary plot
* docs/images/servo_timeseries.png          one episode, without and with compensation

    uv run --extra sim --with matplotlib python tools/servo_latency_experiment.py
    (add --quick for a smaller run)
"""

from __future__ import annotations

import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from rcfc.config import Config
from rcfc.perception.servo import ServoGains
from rcfc.sim.servo_sim import (
    Compensation,
    DetectorModel,
    EpisodeConfig,
    MuJoCoPlant,
    run_episode,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results/3b"
IMAGES = ROOT / "docs/images"
LATENCIES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
GAINS = (2.5, 6.0)
LIMITS = [j.to_limit() for j in Config().robot.joints]


def episode(args: tuple[float, float, str, int, float, str]) -> dict[str, object]:
    gain, latency, comp, seed, duration, plant = args
    cfg = EpisodeConfig(
        duration_s=duration,
        seed=seed,
        compensation=Compensation(comp),
        gains=ServoGains(gain=gain),
        detector=DetectorModel(latency_s=latency),
    )
    result = run_episode(cfg, LIMITS, MuJoCoPlant() if plant == "mujoco" else None)
    return {
        "plant": plant,
        "gain": gain,
        "latency_s": latency,
        "compensation": comp,
        "seed": seed,
        **result.metrics(),
    }


def run(jobs: list[tuple], workers: int) -> list[dict[str, object]]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(episode, jobs, chunksize=4))


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})


def summarise(rows: list[dict[str, object]]) -> dict[tuple, dict[str, float]]:
    groups: dict[tuple, list[dict[str, object]]] = {}
    for r in rows:
        groups.setdefault((r["gain"], r["compensation"], r["latency_s"]), []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        out[key] = {
            m: float(np.mean([float(r[m]) for r in rs]))  # type: ignore[arg-type]
            for m in ("in_view", "centered", "rms_error_px", "lost_events", "joint_travel_rad")
        }
        out[key]["n"] = len(rs)
    return out


def print_table(summary: dict[tuple, dict[str, float]], title: str) -> None:
    print(f"\n{title}")
    print("gain comp     latency  in_view centered rms_px lost travel_rad  n")
    for (gain, comp, lat), m in summary.items():
        print(
            f"{gain:4.1f} {comp:<8} {lat:6.2f}  {m['in_view']:7.3f} {m['centered']:8.3f} "
            f"{m['rms_error_px']:6.1f} {m['lost_events']:4.1f} {m['joint_travel_rad']:10.1f} "
            f"{int(m['n']):2d}"
        )


def plot(summary: dict[tuple, dict[str, float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"none": "#c0392b", "ego": "#2e86c1", "predict": "#1e8449"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for row, gain in enumerate(GAINS):
        for col, (metric, label) in enumerate(
            [
                ("centered", "time centred (<64 px)"),
                ("rms_error_px", "RMS image error (px)"),
                ("joint_travel_rad", "joint travel in 60 s (rad)"),
            ]
        ):
            ax = axes[row, col]
            for comp in ("none", "ego", "predict"):
                xs = [lat for (g, c, lat) in summary if g == gain and c == comp]
                ys = [summary[(gain, comp, x)][metric] for x in xs]
                ax.plot(xs, ys, "o-", color=colors[comp], label=comp)
            ax.set_title(f"gain {gain:g}/s: {label}", fontsize=10)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("detection latency (s)")
    axes[0, 0].legend(title="compensation")
    fig.suptitle("Simulated visual servoing vs detection latency (kinematic servo model)")
    fig.tight_layout()
    fig.savefig(IMAGES / "servo_latency.png", dpi=120)


def plot_timeseries(duration: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    base = EpisodeConfig(
        duration_s=duration,
        seed=1,
        gains=ServoGains(gain=6.0),
        detector=DetectorModel(latency_s=0.2),
    )
    for ax, comp in zip(axes, ("none", "predict"), strict=True):
        r = run_episode(replace(base, compensation=Compensation(comp)), LIMITS)
        ax.plot(r.time_s, r.true_px[:, 0] - r.intrinsics.cx, label="u - cx (horizontal)")
        ax.plot(r.time_s, r.true_px[:, 1] - r.intrinsics.cy, label="v - cy (vertical)")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylim(-400, 400)
        ax.set_ylabel("true cat centre\nminus image centre (px)")
        ax.set_title(f"compensation = {comp} (gain 6/s, latency 0.2 s, seed 1)", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(IMAGES / "servo_timeseries.png", dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = range(3) if args.quick else range(10)
    duration = 30.0 if args.quick else 60.0
    comps = [c.value for c in Compensation]

    jobs = [
        (g, lat, c, s, duration, "kinematic")
        for g, lat, c, s in itertools.product(GAINS, LATENCIES, comps, seeds)
    ]
    rows = run(jobs, args.workers)
    write_csv(rows, RESULTS / "servo_latency.csv")
    summary = summarise(rows)
    print_table(summary, "kinematic servo model")
    plot(summary)

    mj_jobs = [
        (6.0, lat, c, s, duration, "mujoco")
        for lat, c, s in itertools.product((0.0, 0.2), ("none", "predict"), range(3))
    ]
    mj_rows = run(mj_jobs, args.workers)
    write_csv(mj_rows, RESULTS / "servo_latency_mujoco.csv")
    print_table(summarise(mj_rows), "MuJoCo servo model (subset)")
    plot_timeseries(duration)


if __name__ == "__main__":
    main()
