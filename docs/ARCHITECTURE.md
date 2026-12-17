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
| `rcfc.robot` | `RobotArm` interface, value types, `MockRobotArm`, factory | 1B ✔ |
| `rcfc.robot` (cont.) | Kinematics, trajectories, MuJoCo and Waveshare backends | 2A–2C, 5 _planned_ |
| `rcfc.safety` | Mode policies, command validation, `SafetyGuard` | 1B ✔ |
| `rcfc.safety` (cont.) | Workspace limits, watchdog | 2C, 5 _planned_ |
| `rcfc.sim` | MJCF model (+ official meshes when fetched), simulated cat and detector, servo experiment | 2A, 2D, 3B ✔ |
| `rcfc.perception` | Camera/video/image input, YOLO cat detection, evaluation ([PERCEPTION.md](PERCEPTION.md)) | 3A ✔ |
| `rcfc.perception` (cont.) | Target selection and filtering, IBVS visual servoing | 3B ✔ (simulation) |
| `rcfc.behaviour` | State machine | 6, 7 _planned_ |
| `rcfc.app` | Backend for the phone app: API, WebSocket, photos, Stop ([APP.md](APP.md)) | 4A ✔ |
| `rcfc.app` (cont.) | Sim/webcam cameras, MJPEG live view, Find My Cat | 4B ✔ (simulation) |
| `rcfc.research` | Experiments and metrics | 9 _planned_ |

The phone app (React + TypeScript + Vite) lives in `web/`; `rcfc serve` serves its build
(`web/dist`) next to the API ([APP.md](APP.md)).

## Robot interface contract

Defined in `src/rcfc/robot/interface.py`; every backend must follow it, and the mock's
tests (`tests/test_mock_arm.py`) are the executable version of it.

| Topic | Rule |
| --- | --- |
| Units | Joint positions rad, velocities rad/s, durations/timeouts/timestamps s |
| Joint order | Order of `capabilities.joints` (default: base, shoulder, elbow, gripper; conventions in HARDWARE.md) |
| States | `DISCONNECTED` → `connect()` → `IDLE` ⇄ `MOVING`; any → `FAULT` |
| `connect()` | Never moves the arm |
| `move_joints(target, duration)` | Non-blocking: validates, starts the motion, returns. One motion at a time; a second raises `RobotBusyError` |
| `wait_until_idle(timeout)` | Blocks; raises `WaitTimeoutError`, `RobotFaultError` or `NotConnectedError` |
| `stop()` | Always accepted, never raises; holds the current position |
| Faults | In `FAULT` every motion raises `RobotFaultError`. `clear_fault()` returns to `IDLE` without moving |
| Restart / reconnect | Interrupted motion is never resumed; no automatic homing |
| Capabilities | `backend`, joint limits, `is_physical`, which feedback exists |
| Errors | Subclasses of `RobotError`; validation failures are `CommandRejectedError` with every violated rule |

| `execute_trajectory(traj)` | Follows any `Trajectory` (e.g. a Cartesian line); must start at the current position |

`move_joints` follows a minimum-jerk profile on every backend (zero velocity and
acceleration at both ends; peak velocity 1.875 × average). The guard validates the actual
profile and, for the RoArm-M2-S, checks the path for table and self-collisions. Maths and
rules: [MOTION.md](MOTION.md).

**Safety guard.** `rcfc.robot.factory.create_robot(config)` always returns the backend
wrapped in `SafetyGuard`, which implements the same interface and runs
`validate_joint_command` / `validate_trajectory` (mode policy, joint limits, NaN/inf,
duration, per-joint peak velocity and acceleration) and the collision check before
anything reaches the backend. There is no configuration path to an
unguarded arm.

**Time.** Backends take a `Clock` (`SystemClock` or `FakeClock`). The mock computes its
position from the clock, so tests are deterministic and need no threads or sleeps.

**MuJoCo backend.** `rcfc.sim.arm.MuJoCoRobotArm` (Milestone 2A) runs the RoArm-M2-S MJCF
model under the same contract. Joints are driven by position actuators that follow the
same trajectory (minimum jerk) as the mock; physics is stepped lazily up to the clock's time, so
`FakeClock` tests stay deterministic. A motion ends when the joints have settled at the
target; a joint lagging its reference by more than 0.35 rad (e.g. blocked by the floor)
or failing to settle within 1 s puts the arm in `FAULT`, holding position. The model
comes from `rcfc.sim.model.load_model`: Waveshare's meshes when fetched (`rcfc.sim.meshes`,
`rcfc fetch-meshes`), otherwise the MJCF's bounding boxes.

## Conventions

- **Units:** SI — metres, radians, seconds. Vendor units are converted only inside the
  hardware backend.
- **Frames:** `base` (fixed to the arm's mounting, +x forward, +z up), `link1`–`link3`
  (URDF joint frames), `tcp` (gripper tip), `camera` (wrist camera, OpenCV optical
  convention). Definitions and maths in [KINEMATICS.md](KINEMATICS.md); code in
  `rcfc.robot.kinematics` (pure NumPy, shared by simulation and hardware).
- **Configuration:** TOML validated by pydantic; unknown keys are errors.
- **Extension points:** ROS 2 nodes or learned policies can later replace components at
  the boundaries above without bypassing `safety`.
