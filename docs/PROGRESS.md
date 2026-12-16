# Progress

_Last updated: 2026-12-16_

## Current milestone

**Milestone 1A — Project foundation** (week 1). In review.

## Completed milestones

| Milestone | Date | Notes |
| --- | --- | --- |
| 0 — Requirements and architecture | 2026-12-16 | Scope, MVP, risks, 12-week plan agreed |

## Implemented functionality

- Repository layout (`src/rcfc`, `tests`, `configs`, `docs`), uv project with lock file.
- `rcfc.config`: typed TOML configuration; safe defaults (simulation, mock backend);
  unknown keys rejected; physical actuation needs four explicit settings.
- `rcfc.log`: console logging plus JSON-lines file per run with a run id.
- `rcfc` CLI: `info`, `check-env`.
- Ruff lint and format, pytest, GitHub Actions CI on Ubuntu and Windows.
- Documentation skeleton (this folder, `README.md`, `AGENTS.md`).

## Verified tests

- 2026-12-16, Linux, Python 3.12.3: `uv run pytest` → 24 passed; `ruff check` and
  `ruff format --check` clean. Windows to be confirmed by CI and on the development
  laptop.

## Known issues and limitations

- PyTorch is not in `uv.lock` yet; `uv sync` removes a hand-installed torch (see
  DEVELOPMENT.md). To be fixed in 3A with a CUDA 12.8 index.
- No license chosen yet.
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

## Next recommended task

**Milestone 1B — Robot abstraction:** `RobotArm` interface with clear semantics (frames,
SI units, blocking vs. asynchronous, errors, cancellation), joint state representation,
`MockRobotArm`, command validation against joint limits, operational-mode restrictions,
basic fault handling.
