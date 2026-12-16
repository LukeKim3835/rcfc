# Requirements

Scope agreed in Milestone 0 (2026-12-16). Changes to scope are discussed before they are
made and recorded in [PROGRESS.md](PROGRESS.md#decisions).

## MVP

| Area | Requirement |
| --- | --- |
| Robot | Common `RobotArm` interface with `MockRobotArm`, `MuJoCoRobotArm` and `WaveshareRobotArm`; simulation is the default |
| Kinematics | MuJoCo model, forward kinematics, analytical IK, Jacobian, minimum-jerk trajectories; derived by hand and validated numerically |
| Perception | Cat detection with a pretrained YOLO model (COCO `cat` class), multi-frame tracking, image-based visual servoing; simulation before hardware |
| Behaviour | Rule-based state machine: Idle, Search, Track, Capture, Play, Stop, Fault |
| Safety | Joint, velocity, acceleration and workspace limits; host watchdog; physical 12 V e-stop; no motion after restart without an explicit command |
| Application | FastAPI + WebSocket backend; mobile PWA with live view, Find My Cat, photo capture, gallery, status, Stop; home LAN only, token authentication |
| Play | Supervised mode only: stringless rigid toy, three motion patterns, session time limit |
| Evaluation | Detection accuracy, latency, tracking error, sim-vs-real joint error, stop time; stored as CSV/SQLite with reproducible plots |

## Stretch (only after the MVP gate, week 8)

- Fixed second camera (dual-camera setup), WebRTC streaming, remote access over VPN.
- Rule-based adaptation (change pattern on lost interest) and interaction statistics.
- Heartbeat timeout in the arm's ESP32 firmware (may be promoted to MVP depending on what
  the stock firmware provides).

## Future work (out of scope)

ROS 2 / MoveIt 2, multi-armed bandits or reinforcement learning, LeRobot imitation
learning, SmolVLA, automatic tool changing.

## MVP acceptance criteria

Targets are revised once, after the first real-hardware measurements in week 4. Only
measured results are reported; simulated results are labelled as such.

- [ ] **Find My Cat:** after the app request, the cat (or a stand-in target) is centred in
      the image within 30 s in at least 16 of 20 trials.
- [ ] **Tracking:** for a slowly moving target, the target centre stays inside the central
      region in at least 70 % of frames; reacquisition success rate after loss is reported.
- [ ] **Photo:** a captured photo appears in the phone gallery within 5 s.
- [ ] **Stop:** time from app Stop to standstill is measured and reported; the physical
      e-stop cuts arm power immediately.
- [ ] **Watchdog:** on loss of communication the arm reaches a safe state within the
      configured time; after reconnection or reboot it does not move without an explicit
      command.
- [ ] **Kinematics:** FK/IK agree with MuJoCo numerically (automated tests); real
      end-effector position error is measured and reported.
- [ ] **Sim vs real:** the same joint trajectory is run on both; error plots are presented.
- [ ] **Play:** stringless toy, three motion patterns, speed limit, session time limit,
      enabled only in supervised mode.
- [ ] **CI:** all tests pass in CI without hardware (mock/MuJoCo backends).
- [ ] **Portfolio:** README, architecture diagram, 2–3 minute demo video, results report.
