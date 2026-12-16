# Roadmap

Twelve weeks, 2026-12-16 to 2027-03-09; 2027-03-10 to 03-14 is unplanned buffer.
The full plan with rationale is in the Milestone 0 plan document; this file is the
working copy.

## Gates

| Date | Gate |
| --- | --- |
| 2026-12-22 | Arm ordered; provisional decisions (camera placement, remote access, repo) final |
| 2027-01-19 | Real arm verified: same code moves sim and real arm, e-stop wired, watchdog works |
| 2027-02-09 | **MVP gate**: acceptance criteria in [REQUIREMENTS.md](REQUIREMENTS.md) checked |
| 2027-02-23 | Feature freeze |

If a gate is missed, the next week fixes the gate before starting new work. Stretch
goals are cut first.

## Weekly plan

| Week | Dates | Milestones | Main work | Demo |
| --- | --- | --- | --- | --- |
| W1 | 12/16–12/22 | 0, 1A, 1B | Scope, order arm, repo/uv/ruff/pytest/CI, `RobotArm` interface, mock, command validation, modes | Mock arm rejects out-of-limit commands |
| W2 | 12/23–12/29 | 2A, 3A | MuJoCo + MJCF model, joint control; YOLO cat detection, precision/recall/latency on public video | Arm moves in MuJoCo; cat boxes on webcam |
| W3 | 12/30–1/5 | 2B, 2C | FK, analytical vs. Jacobian IK, workspace plot, minimum-jerk trajectories, limits, `MuJoCoRobotArm` | Click a target, arm reaches it smoothly |
| W4 | 1/6–1/12 | 5 | Unbox, verify firmware/JSON/feedback from official docs, `WaveshareRobotArm`, joint calibration, unloaded motion, e-stop wiring | Same code moves sim and real arm |
| W5 | 1/13–1/19 | 5, 3B | Watchdog, no motion after restart, Fault state; sim-vs-real measurement; tracking + virtual-camera visual servoing, latency injection | Simulated camera follows a moving target |
| W6 | 1/20–1/26 | 3B, 6 | Wrist camera mount, real visual servoing (plush toy), search/reacquire, Find My Cat loop | Real arm finds a plush toy and photographs it |
| W7 | 1/27–2/2 | 4 | FastAPI + WebSocket + SQLite, MJPEG stream, 5 PWA screens, token auth | iPhone: Find → photo received |
| W8 | 2/3–2/9 | 7 | Stringless toy module, 3 motion patterns, session limit, supervised-mode gate, integration test | **MVP gate** |
| W9 | 2/10–2/16 | 8 (stretch) | Real cat sessions, rule-based adaptation or firmware heartbeat | First play video |
| W10 | 2/17–2/23 | Stretch | One of: fixed camera, VPN access, ROS 2 bridge; feature freeze | Chosen stretch |
| W11 | 2/24–3/2 | 9 | Measurements, reproducible plots, demo filming | Results figures |
| W12 | 3/3–3/9 | 9 | Technical report, README, diagrams, video edit | Public repo + 2–3 min video |

If the arm arrives late, W7 (app) moves earlier and hardware integration moves later.
