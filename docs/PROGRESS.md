# Progress

_Last updated: 2026-12-16_

## Current milestone

**Milestone 1B — Robot abstraction** (week 1). In review.

## Completed milestones

| Milestone | Date | Notes |
| --- | --- | --- |
| 0 — Requirements and architecture | 2026-12-16 | Scope, MVP, risks, 12-week plan agreed |
| 1A — Project foundation | 2026-12-16 | PR #1 merged |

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

## Verified tests

- 2026-12-16, 1A, Linux, Python 3.12.3: 24 passed; CI green on Ubuntu and Windows.
- 2026-12-16, 1B, Linux, Python 3.12.3: `uv run pytest` → 71 passed; `ruff check` and
  `ruff format --check` clean; `rcfc mock-demo` run in all four modes.

## Known issues and limitations

- PyTorch is not in `uv.lock` yet; `uv sync` removes a hand-installed torch (see
  DEVELOPMENT.md). To be fixed in 3A with a CUDA 12.8 index.
- No license chosen yet.
- Mock motion is linear interpolation with no acceleration limit; smooth profiles and
  acceleration checks come in 2C. Joint limits are placeholders, not RoArm values.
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
| 2026-12-16 | Wrist camera + stringless toy; fixed webcam is stretch | Provisional until 12/22 |
| 2026-12-16 | Home LAN + token auth; VPN access is stretch | Provisional until 12/22 |
| 2026-12-16 | pydantic for config validation (also used by FastAPI later) | Confirmed (1A) |
| 2026-12-16 | Unattended monitoring: slow camera aiming allowed (25 % speed), no play; real arm only after validation | Confirmed (Luke) |
| 2026-12-16 | Robot interface: non-blocking `move_joints` + `wait_until_idle`; one motion at a time; safety as a wrapper (`SafetyGuard`) | Proposed (1B) |

## Next recommended task

**Milestone 2A — MuJoCo fundamentals:** check Waveshare's `roarm_ws` for an official
RoArm-M2 URDF/meshes, build a first MJCF model (labelled approximate if needed), render
and control joints, and implement `MuJoCoRobotArm` against the same interface contract.
In parallel (3A): YOLO cat detection on recorded video.
