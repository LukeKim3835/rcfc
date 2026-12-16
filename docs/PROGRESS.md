# Progress

_Last updated: 2026-12-16_

## Current milestone

**Milestone 2C — Motion planning** (week 1, ahead of plan). In review.

## Completed milestones

| Milestone | Date | Notes |
| --- | --- | --- |
| 0 — Requirements and architecture | 2026-12-16 | Scope, MVP, risks, 12-week plan agreed |
| 1A — Project foundation | 2026-12-16 | PR #1 merged |
| 1B — Robot abstraction | 2026-12-16 | PR #2 merged |
| 2A — MuJoCo fundamentals | 2026-12-16 | PR #3 merged |
| 2B — Robot kinematics | 2026-12-16 | PR #4 merged |

## Implemented functionality

- Repository layout (`src/rcfc`, `tests`, `configs`, `docs`), uv project with lock file.
- `rcfc.config`: typed TOML configuration; safe defaults (simulation, mock backend);
  unknown keys rejected; physical actuation needs four explicit settings.
- `rcfc.log`: console logging plus JSON-lines file per run with a run id.
- `rcfc` CLI: `info`, `check-env`.
- Ruff lint and format, pytest, GitHub Actions CI on Ubuntu and Windows.
- Documentation skeleton (this folder, `README.md`, `AGENTS.md`).
- 1B: `RobotArm` interface with a written contract (units, states, non-blocking motion,
  stop, faults, no auto-resume); value types (`JointLimit`, `JointState`, `ArmStatus`,
  `Capabilities`, `Fault`, `Telemetry`); `MockRobotArm` with linear joint interpolation,
  injectable clock and fault/disconnect injection.
- 1B: per-mode safety policies, pure `validate_joint_command`, `SafetyGuard` wrapper,
  `create_robot` factory that always returns a guarded arm.
- 1B: joint limits in config (placeholders for mock/sim; explicit verified limits
  required for the physical backend); `unattended_motion_validated` flag.
- 1B: `rcfc mock-demo` command.
- 2A: RoArm-M2-S facts collected from official sources with status and source for each
  value (HARDWARE.md); default joint limits replaced by vendor values (base, shoulder,
  elbow, gripper; URDF/firmware convention); still unverified on the real arm.
- 2A: MJCF model `src/rcfc/sim/models/roarm_m2s.xml` (kinematics and inertias from the
  official URDF, bounding-box shapes, position-servo actuators with assumed gains).
- 2A: `MuJoCoRobotArm` under the common contract; `create_robot` builds it for
  `backend = "mujoco"`; tracking-error and settle-timeout faults; floor contact.
- 2A: `rcfc sim-demo [--view]`; `tools/check_mjcf_against_urdf.py`; CI installs MuJoCo.
- 2A: wrist camera in the model (forearm-mounted behind the gripper; mount, tilt and FOV
  assumed); `tools/render_model.py` renders the docs images incl. the camera view.
- 2B: `rcfc.robot.kinematics`: frames (base, link1–3, tcp, camera in OpenCV convention),
  FK as a chain of URDF transforms, geometric Jacobian, analytical TCP IK (up to four
  solutions, limit filtering, closest-to-current choice), damped-least-squares IK for
  any forearm point, `camera_look_at`, pinhole projection. Explained in KINEMATICS.md.
- 2B: `rcfc fk` / `rcfc ik` commands; `tools/plot_workspace.py` (workspace and
  manipulability plot); look-at render in `tools/render_model.py`.
- 2C: `rcfc.robot.trajectory`: minimum-jerk joint trajectories (all backends now follow
  them for `move_joints`), duration from velocity/acceleration limits, sampled
  trajectories, `cartesian_line` (straight TCP line via IK, branch-continuous).
- 2C: `RobotArm.execute_trajectory`; `validate_trajectory`; optional per-joint
  `max_acceleration_rad_s2`; numpy is now a core dependency.
- 2C: `rcfc.robot.collision`: capsule model (table + base self-collision), checked by the
  guard on every commanded path; `sim-demo` shows a refused move into the table;
  `tools/plot_motion.py`. Explained in MOTION.md.

## Verified tests

- 2026-12-16, 1A, Linux, Python 3.12.3: 24 passed; CI green on Ubuntu and Windows.
- 2026-12-16, 1B, Linux, Python 3.12.3: `uv run pytest` → 71 passed; `ruff check` and
  `ruff format --check` clean; `rcfc mock-demo` run in all four modes.
- 2026-12-16, 2A, Linux, Python 3.12.3, MuJoCo 4.1.0: `uv run pytest` → 93 passed
  (22 MuJoCo tests); without MuJoCo installed → 70 passed, 3 skipped. Ruff clean.
  `tools/check_mjcf_against_urdf.py` → max TCP difference 0.000000 mm (500 poses).
  `rcfc sim-demo` headless and `--view` (under Xvfb, auto-closed) both completed; the
  viewer has not yet been tried on the Windows laptop.
- 2026-12-16, 2B, Linux: `uv run pytest` → 109 passed (16 kinematics tests: FK vs MuJoCo
  over 200 configurations to 1e-12 m, Jacobian vs finite differences, analytical IK
  round trip over 300 configurations, numerical vs analytical IK, camera look-at centres
  the target to 0.05 px). Ruff clean. Look-at render: target centred, IK error 0.002 mm.
- 2026-12-16, 2C, Linux: `uv run pytest` → 138 passed (111 passed, 5 skipped without
  MuJoCo). Collision checker vs MuJoCo over 20,000 random configurations:
  no missed collision (MuJoCo 2,773, ours 3,012 at zero margin). Simulated straight line:
  max TCP lag 4.9 mm, final error 0.8 mm (assumed servo gains).

## Known issues and limitations

- PyTorch is not in `uv.lock` yet; `uv sync` removes a hand-installed torch (see
  DEVELOPMENT.md). To be fixed in 3A with a CUDA 12.8 index.
- No license chosen yet.
- Mock motion is linear interpolation with no acceleration limit; smooth profiles and
  acceleration checks come in 2C.
- Joint limits and model parameters are vendor values, not yet verified on our arm; the
  sources disagree on the elbow and gripper ranges (HARDWARE.md). URDF link masses sum
  to about half the stated arm weight, so simulated dynamics are approximate. Servo
  gains in the model are assumed.
- Collision model covers the table plane and the base only (not upper arm vs forearm, not
  the cat or other obstacles); environment assumed to be a flat table at the base.
- Acceleration limits unknown (not checked) until measured on the arm.
- `rcfc sim-demo --view` was only run under a virtual display (Xvfb) in the cloud, not
  yet on Windows.
- No watchdog yet (Milestone 5). `wait_until_idle` polls every 10 ms, so with a real
  clock it can return up to one poll late.
- Luke's role in the earlier group project is not yet written (PROJECT_OVERVIEW.md).

## Decisions

| Date | Decision | Status |
| --- | --- | --- |
| 2026-12-16 | Arm: Waveshare RoArm-M2-S | Confirmed |
| 2026-12-16 | Enlistment 2027-03-15; work ends 2027-03-09 | Confirmed |
| 2026-12-16 | Windows-native Python 3.12 + uv; no WSL2 for now | Confirmed |
| 2026-12-16 | Project name RCFC, package `rcfc`, public GitHub repo | Confirmed |
| 2026-12-16 | ROS 2, learned policies, VLA are future work | Confirmed |
| 2026-12-16 | Physical 12 V e-stop is part of the MVP | Confirmed |
| 2026-12-16 | Wrist camera + stringless toy; fixed webcam is stretch | Wrist camera confirmed 12/16; rest provisional until 12/22 |
| 2026-12-16 | Home LAN + token auth; VPN access is stretch | Provisional until 12/22 |
| 2026-12-16 | pydantic for config validation (also used by FastAPI later) | Confirmed (1A) |
| 2026-12-16 | Unattended monitoring: slow camera aiming allowed (25 % speed), no play; real arm only after validation | Confirmed (Luke) |
| 2026-12-16 | Robot interface: non-blocking `move_joints` + `wait_until_idle`; one motion at a time; safety as a wrapper (`SafetyGuard`) | Confirmed (1B merged) |
| 2026-12-16 | Joint names/angles follow the official URDF (`base, shoulder, elbow, gripper`); the arm is modelled with its standard gripper as delivered | Proposed (2A) |
| 2026-12-16 | Wrist camera fixed on the forearm just behind the gripper (not on the moving jaw) | Confirmed (Luke) |
| 2026-12-16 | Model uses primitive shapes, not Waveshare's meshes (no license file in `roarm_ws`) | Proposed (2A) |

## Next recommended task

**When the arm arrives:** the read-only checks in HARDWARE.md's arrival checklist, then
compare measured joint angles and TCP positions with `rcfc fk`.
**Milestone 3A — cat detection** (can start now, no arm needed): YOLO on recorded video,
precision/recall/latency. **Milestone 5** once the arm is here: Waveshare backend
streaming the same trajectories. Choose the actual camera (FOV) and bracket.
