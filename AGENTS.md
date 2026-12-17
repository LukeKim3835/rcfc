# AGENTS.md — instructions for AI coding sessions

This file is read by AI coding agents (Codex, Claude Code, and similar) working in this
repository. It is the persistent context a new session needs; keep it current.

## Project in brief

RCFC (Robotic Companion for Cats): a Waveshare RoArm-M2-S with a wrist camera that finds,
tracks and photographs a cat and supports supervised, stringless play. Solo portfolio
project for a robotics master's application. Hard deadline: work ends 2027-03-09.

Read first: `docs/PROGRESS.md` (where we are), then `docs/REQUIREMENTS.md` and
`docs/ARCHITECTURE.md`. Safety rules are in `docs/SAFETY.md` and are non-negotiable.

## Working agreement with the owner (Luke)

- Talk to Luke in **Korean**. Write code, comments, docs, commit messages and identifiers
  in **English**.
- Work one milestone at a time, in small, meaningful commits. Do not implement the whole
  project in one go.
- Explain important robotics concepts (frames, FK/IK, Jacobians, trajectories, control,
  visual servoing) when they come up; Luke wants to learn them, not just receive code.
- Ask before major architectural, hardware or scope decisions. Handle routine
  implementation decisions yourself.
- At the end of each milestone, report in Korean with: Summary, Files Changed, Engineering
  Explanation, Testing (actual results), Manual Verification, Known Limitations, Learning
  Points, Next Milestone. Update `docs/PROGRESS.md`.

## Hard rules

1. **Never fabricate results.** Report only tests you actually ran and their real output.
   Label simulated results as simulated.
2. **Never invent hardware facts** (commands, joint limits, dimensions, speeds, feedback).
   Use official Waveshare documentation; mark anything unverified as such in
   `docs/HARDWARE.md`.
3. **Simulation is the default.** Physical actuation requires the `waveshare` backend, a
   non-simulation mode, `allow_physical_actuation = true` and a serial port, all set
   explicitly (enforced in `src/rcfc/config.py`). Never weaken this check, never commit a
   config that enables it, and never assume hardware is connected.
4. Every arm command goes through the safety layer: get arms from
   `rcfc.robot.factory.create_robot`, which wraps them in `SafetyGuard`. No automatic homing after a fault, no
   resuming interrupted motion after reconnection or reboot.
5. Learned or adaptive behaviour must stay behind deterministic safety constraints. No
   reinforcement-learning exploration on a live animal.
6. Preserve working functionality; CI must stay green without hardware or GPU.

## Commands

```bash
uv sync                    # install core + dev dependencies
uv sync --extra sim        # + MuJoCo
uv run rcfc fetch-meshes   # official arm meshes into data/meshes (git-ignored)
uv sync --extra vision     # + OpenCV
uv sync --extra detect     # + Ultralytics YOLO, PyTorch, OpenCV (cat detection)
uv run pytest              # tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv run rcfc info           # resolved configuration
uv run rcfc mock-demo      # mock arm + safety guard scenarios
uv run rcfc sim-demo       # MuJoCo arm model (needs --extra sim); --view opens the viewer
uv run rcfc sim-view       # MuJoCo viewer with joint sliders (no safety guard, sim only)
uv run rcfc fk 0 0 1.5708  # forward kinematics; `rcfc ik X Y Z` for inverse
uv run rcfc detect         # cat detection on webcam 0 (--video, --image, --track)
uv run rcfc eval-detect data/eval/coco-val2017-cat/manifest.json   # after tools/build_detection_eval_sets.py
uv run rcfc servo-sim      # simulated visual servoing with injected detection latency
uv run rcfc servo-sim --view --compare none   # watch it (sim + vision extras)
uv sync --extra sim --extra vision --extra app   # + phone app backend
uv run rcfc serve          # phone app backend (docs/APP.md); --camera sim|sim-lite|webcam|test
uv run python tools/find_trials.py --trials 20   # simulated Find My Cat success rate
cd web && npm ci && npm run build   # phone app (typecheck + build to web/dist)
```

## Conventions

- Python 3.12, `src/` layout, package `rcfc`. Dependencies managed by uv; commit `uv.lock`.
- SI units everywhere: metres, radians, seconds. Convert to vendor units (degrees, raw
  servo steps) only at the hardware boundary, in the backend.
- Configuration in TOML under `configs/`, validated by pydantic models in `rcfc.config`.
  Unknown keys are errors.
- Use `rcfc.log.get_logger(__name__)`; pass structured data via `extra={"data": {...}}`.
- Tests that need hardware use `@pytest.mark.hardware` and never run in CI. Tests that need
  MuJoCo use `@pytest.mark.sim` and `pytest.importorskip("mujoco")`; CI installs the `sim`
  extra so they run there.
- Every motion goes through `rcfc.robot.trajectory` objects (minimum jerk for
  `move_joints`); the guard checks limits and collisions on the path (docs/MOTION.md).
- Joint order and angle conventions: `base, shoulder, elbow, gripper`, URDF convention
  (docs/HARDWARE.md). The MJCF model is `src/rcfc/sim/models/roarm_m2s.xml`; after changing
  its kinematics run `tools/check_mjcf_against_urdf.py`, and keep
  `src/rcfc/robot/kinematics.py` in step (tests compare the two).
- Waveshare's STL meshes have no license: download them with `rcfc fetch-meshes`, never
  commit them or anything that reproduces their shape beyond fitted bounds. Code must
  work without them (box fallback; mesh tests skip). After changing collision pieces run
  `tools/fit_collision_capsules.py --write` (tests check containment).
- Perception code must not import Ultralytics, PyTorch or OpenCV at module level; tests
  inject fake models (`tests/test_detector.py`) so CI never downloads weights. Tests that
  need OpenCV use `pytest.importorskip("cv2")`; CI installs the `vision` extra.
- App code (`rcfc.app`) commands the arm only through `Runtime.move_to` (guarded arm, arm
  lock, cancel check inside the lock). Stop must never wait for a job.
- Phone app (`web/`): TypeScript strict; keep the STOP button visible on every screen;
  API types in `web/src/api.ts` mirror `Runtime.status()` and `Photo`; CI runs
  `npm run build`.
- Avoid new dependencies unless they clearly pay for themselves; heavy ones go in optional
  extras.
- Do not duplicate information across docs; link instead.
