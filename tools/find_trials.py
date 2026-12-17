"""Run Find My Cat N times in simulation and report the MVP metric (found within 30 s).

SIMULATION ONLY: simulated wrist camera (schematic renderer, same camera model as the
MuJoCo one), simulated cat and simulated detector, MuJoCo arm backend, real time.
Each trial: new seed for the cat's path and start position (anywhere in front of or
beside the robot) and for the detector noise; the arm starts from the zero pose.

    uv run --extra sim --extra vision --extra app python tools/find_trials.py \
        --trials 20 --mode supervised_interaction \
        --out docs/results/4b/find_trials_supervised_interaction.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rcfc.app.detection import SimulatedCatDetector
from rcfc.app.serve import ServeOptions, build_runtime
from rcfc.app.sources import APP_CAT, SimulatedCat
from rcfc.config import Config


def trial(seed: int, mode: str, backend: str) -> dict:
    rng = np.random.default_rng(10_000 + seed)
    radius = rng.uniform(APP_CAT.min_radius_m, APP_CAT.max_radius_m)
    azimuth = rng.uniform(-APP_CAT.max_azimuth_rad, APP_CAT.max_azimuth_rad)
    start = (radius * math.cos(azimuth), radius * math.sin(azimuth))
    with tempfile.TemporaryDirectory() as tmp:
        config = Config.model_validate(
            {
                "mode": mode,
                "paths": {"data_dir": tmp},
                "logging": {"directory": None, "level": "WARNING"},
            }
        )
        rt = build_runtime(config, ServeOptions(camera="sim-lite", backend=backend))
        rt.camera.cat = SimulatedCat(seed, replace(APP_CAT, start=start))  # type: ignore[attr-defined]
        rt.finder.detector = SimulatedCatDetector(rt.camera.intrinsics, seed=seed)  # type: ignore[attr-defined]
        rt.start()
        try:
            time.sleep(0.3)
            job = rt.finder.start()
            while rt.job is not None:
                time.sleep(0.05)
        finally:
            rt.close()
    return {
        "seed": seed,
        "start_azimuth_deg": round(math.degrees(azimuth), 1),
        "start_radius_m": round(radius, 2),
        "state": job.state,
        **job.result,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--mode", default="supervised_interaction")
    p.add_argument("--backend", default="mujoco", choices=["mujoco", "mock"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = []
    for seed in range(args.first_seed, args.first_seed + args.trials):
        row = trial(seed, args.mode, args.backend)
        rows.append(row)
        print(json.dumps(row), flush=True)
    found = [r for r in rows if r.get("found")]
    times = [r["time_s"] for r in found]
    summary = {
        "simulated": True,
        "mode": args.mode,
        "backend": args.backend,
        "trials": len(rows),
        "found": len(found),
        "found_within_30s": sum(t <= 30.0 for t in times),
        "median_time_s": round(statistics.median(times), 2) if times else None,
        "max_time_s": round(max(times), 2) if times else None,
        "median_error_px": (
            round(statistics.median(r["error_px"] for r in found), 1) if found else None
        ),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "trials": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
