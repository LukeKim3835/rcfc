# RCFC — Robotic Companion for Cats

[![CI](https://github.com/lukekim3835/rcfc/actions/workflows/ci.yml/badge.svg)](https://github.com/lukekim3835/rcfc/actions/workflows/ci.yml)

A low-cost robotic arm with a wrist-mounted camera that **finds, tracks and photographs a
cat** on request from a phone, and supports **supervised, stringless play** — built with a
simulation-first workflow (MuJoCo), a strict safety layer, and measured real-world results.

> **Status:** Milestone 2D (model refinement). The RoArm-M2-S model, built from Waveshare's
> official URDF and meshes, runs behind the same interface and safety guard as the mock
> (`uv run --extra sim rcfc sim-demo --view`), with forward/inverse kinematics and camera
> aiming ([docs/KINEMATICS.md](docs/KINEMATICS.md)), minimum-jerk and straight-line motion
> with collision checks ([docs/MOTION.md](docs/MOTION.md)); the real arm comes next. See
> [docs/PROGRESS.md](docs/PROGRESS.md) for the current state.

![MuJoCo model of the RoArm-M2-S in three poses](docs/images/mujoco_roarm_m2s.png)
![Scene view and simulated wrist-camera view](docs/images/mujoco_wrist_camera.png)

RCFC is an independent rebuild, by Luke Kim, of a concept first explored in a university
group project. What came from that project and what is new is set out in
[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md#prior-work-and-independent-contributions).

## MVP in one sentence

The owner taps **Find My Cat** in a mobile web app; the arm scans, detects the cat,
centres it in the image, sends a photo to the phone, and — only with a person present —
plays with a stringless toy, and can be stopped at any time by software or a physical
emergency stop.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Full Windows instructions are
in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

```powershell
git clone https://github.com/lukekim3835/rcfc.git
cd rcfc
uv sync --extra sim          # core + dev tools + MuJoCo
uv run rcfc fetch-meshes     # official arm meshes (downloaded, not part of this repo)
uv run pytest                # run the tests
uv run rcfc info             # show the resolved configuration (simulation by default)
uv run rcfc check-env        # report MuJoCo / OpenCV / PyTorch availability
```

Phone app (simulated arm, camera and cat): see [docs/APP.md](docs/APP.md).

```powershell
uv sync --extra sim --extra vision --extra app
cd web; npm install; npm run build; cd ..
uv run rcfc serve            # prints a URL + QR code for the phone (same Wi-Fi)
```

## Repository layout

```text
src/rcfc/
  config.py      typed configuration; simulation is the default, actuation needs explicit opt-in
  log.py         console + JSON-lines logging with a run id
  cli.py         `rcfc` command-line entry point
  robot/         RobotArm interface, mock backend, factory (MuJoCo, Waveshare later)
  safety/        mode policies, command validation, SafetyGuard (watchdog later)
  sim/           MuJoCo model, virtual camera, fault injection             — Milestone 2A+
  perception/    camera, cat detection, tracking                           — Milestone 3A+
  behaviour/     rule-based state machine                                   — Milestone 6+
  app/           phone app backend: API, WebSocket, live view, Find My Cat  — Milestone 4
web/             phone app (React + TypeScript + Vite)                     — Milestone 4
  research/      experiments, metrics, analysis                             — Milestone 9+
configs/         TOML configuration files
tests/           pytest suite (runs without hardware)
docs/            project documentation (start with PROJECT_OVERVIEW.md)
```

## Documentation

| Document | Contents |
| --- | --- |
| [PROJECT_OVERVIEW](docs/PROJECT_OVERVIEW.md) | Motivation, prior work vs. independent contributions |
| [REQUIREMENTS](docs/REQUIREMENTS.md) | MVP scope, stretch goals, acceptance criteria |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Components, data flow, conventions (frames, units) |
| [ROADMAP](docs/ROADMAP.md) | 12-week schedule and gates |
| [HARDWARE](docs/HARDWARE.md) | Arm, camera, power, e-stop; verified vs. unverified facts |
| [SAFETY](docs/SAFETY.md) | Operational modes and safety rules |
| [DEVELOPMENT](docs/DEVELOPMENT.md) | Environment setup, commands, workflow |
| [RESEARCH](docs/RESEARCH.md) | Research questions and metrics |
| [APP](docs/APP.md) | Phone app and backend: running it, Find My Cat, API, security |
| [PROGRESS](docs/PROGRESS.md) | Current milestone, decisions, known issues |

## Future work

ROS 2 / MoveIt 2 integration, learned interaction policies (bandits, imitation learning
with LeRobot, VLA models such as SmolVLA) and automatic tool changing are designed-for
extension points, deliberately outside the MVP. Any learned policy will sit behind the
same deterministic safety layer.

## License

Not yet chosen. Until a license is added, all rights are reserved by the author.
