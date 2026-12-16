# Architecture

> Status: initial design (Milestone 1A). Sections are filled in as components are built;
> anything not yet implemented is marked _planned_.

## Overview

One Python package, `rcfc`, run as a single process (API server + fixed-rate control
loop, target 20–30 Hz). Every command to the arm passes through the safety layer before
reaching a backend that implements the common `RobotArm` interface. The backend is chosen
by configuration; the default is simulation.

```text
 Phone (PWA) ──HTTP/WebSocket──▶ app (FastAPI)
                                    │ requests (find, capture, play, stop)
                                    ▼
 camera ─▶ perception ──targets──▶ behaviour (state machine)
                                    │ motion requests
                                    ▼
                                 safety  (mode rules, limits, watchdog, faults)
                                    │ validated commands
                                    ▼
                          RobotArm interface
                 ┌──────────────┼───────────────┐
           MockRobotArm   MuJoCoRobotArm   WaveshareRobotArm ──USB serial (JSON)──▶ RoArm-M2-S
                                                                     ▲
                                        physical 12 V e-stop ────────┘ (independent of software)
```

## Packages

| Package | Responsibility | Milestone |
| --- | --- | --- |
| `rcfc.config` | Typed, validated configuration; actuation opt-in checks | 1A ✔ |
| `rcfc.log` | Console and JSON-lines logging | 1A ✔ |
| `rcfc.cli` | `rcfc` command | 1A ✔ |
| `rcfc.robot` | `RobotArm` interface, joint state, backends, kinematics, trajectories | 1B, 2B, 2C, 5 _planned_ |
| `rcfc.safety` | Command validation, mode restrictions, limits, watchdog, faults | 1B+ _planned_ |
| `rcfc.sim` | MJCF model, virtual camera, simulated targets, fault injection | 2A, 3B _planned_ |
| `rcfc.perception` | Camera input, detection, tracking, target selection | 3A, 3B _planned_ |
| `rcfc.behaviour` | State machine | 6, 7 _planned_ |
| `rcfc.app` | Backend API for the PWA | 4 _planned_ |
| `rcfc.research` | Experiments and metrics | 9 _planned_ |

The PWA frontend (React + TypeScript + Vite) will live in a separate top-level folder
when Milestone 4 starts.

## Conventions

- **Units:** SI — metres, radians, seconds. Vendor units are converted only inside the
  hardware backend.
- **Frames:** `base` (fixed to the arm's mounting), `tool` (end effector), `camera`
  (optical frame of the wrist camera). Exact definitions are added with the kinematics in
  Milestone 2B.
- **Configuration:** TOML validated by pydantic; unknown keys are errors.
- **Extension points:** ROS 2 nodes or learned policies can later replace components at
  the boundaries above without bypassing `safety`.
