# Progress

_Last updated: 2026-12-17_

## Current milestone

**Milestone 4 — Phone app and backend** (week 1, ahead of plan). 4A (backend core),
4B (live view, Find My Cat) and 4C (phone app) in review. Next: Luke tries it from the
iPhone. 3B's real-arm part waits for the hardware.

## Completed milestones

| Milestone | Date | Notes |
| --- | --- | --- |
| 0 — Requirements and architecture | 2026-12-16 | Scope, MVP, risks, 12-week plan agreed |
| 1A — Project foundation | 2026-12-16 | PR #1 merged |
| 1B — Robot abstraction | 2026-12-16 | PR #2 merged |
| 2A — MuJoCo fundamentals | 2026-12-16 | PR #3 merged |
| 2B — Robot kinematics | 2026-12-16 | PR #4 merged |
| 2C — Motion planning | 2026-12-16 | PR #5 merged |
| 2D — Official meshes, collision refit | 2026-12-16 | PR #6 merged; `sim-view` PR #7 merged |
| 3A — Cat detection | 2026-12-17 | PR #8 merged |
| 3B — Visual servoing (simulation) | 2026-12-17 | PR #9, #10 merged |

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
- 2D: official STL meshes: `rcfc fetch-meshes` (pinned `roarm_ws` commit, SHA-256
  checked, git-ignored, never committed); `rcfc.sim.model.load_model` uses them when
  present (drawn as meshes, colliding as 14 per-piece convex hulls) and falls back to
  the bounding boxes; CI fetches them.
- 2D: collision model refit to the meshes: 14 capsules around mesh pieces plus 2 for the
  camera housing and riser, provably containing the pieces
  (`tools/fit_collision_capsules.py`); upper arm vs forearm self-collision as an elbow
  bound (contact at 3.114 rad); broad phase. Wrist-camera occlusion re-measured with the
  real shapes (`docs/images/wrist_camera_riser.png`, `collision_capsules.png`).

- 3A: `rcfc.perception`: `Detection` type, `YoloCatDetector` (pretrained Ultralytics
  YOLO, COCO cat class only, `detect` and ByteTrack `track`, per-call latency), frame
  sources (webcam, video file, image file/folder), overlay, evaluation (IoU matching,
  precision/recall/F1, AP@0.5, image-level found/false-alarm rates, latency stats),
  evaluation-set manifests for COCO val2017 and Open Images V7, benchmark runner.
- 3A: `[perception]` config section (model, model folder, threshold, input size, device);
  `rcfc detect` (live window, `--track`, `--save`) and `rcfc eval-detect`;
  `tools/build_detection_eval_sets.py`; `detect` extra (Ultralytics, PyTorch, OpenCV,
  lap). Results and method in PERCEPTION.md. CI now installs the `vision` extra.
- 3B: `perception.targeting` (target selection with ByteTrack ids, gating and 3-frame
  confirmation; alpha-beta constant-velocity filter), `perception.servo` (camera model,
  interaction matrix, camera Jacobian, back-projection to the floor, IBVS with velocity,
  joint-range and collision limits), `sim.servo_sim` (cat paths, simulated detector with
  latency/misses/noise/false positives, kinematic and MuJoCo servo models, metrics),
  `rcfc servo-sim`, `tools/servo_latency_experiment.py`.
- 3B: `rcfc servo-sim --view [--compare none] [--save x.mp4]`: scene and wrist-camera
  renders with detection/target overlays (`rcfc.sim.servo_view`); `ServoEpisode` steps an
  episode (same results as before). Method and results in
  PERCEPTION.md.

- 4A: `rcfc.app`: `Runtime` (guarded arm behind one lock, one job at a time, Stop that
  cancels the job and stops the arm, stop latency measured, fault events, 50 Hz status
  monitor), camera base class with a synthetic test camera, SQLite store (photos, events),
  token auth (generated once into `data/app/token.txt`), FastAPI server (status, stop,
  clear fault, ready pose, capture, photo gallery API, WebSocket with status/events/stop),
  `rcfc serve` (LAN URL + QR code), `[app]` config section, `app` extra. APP.md.

- 4B: simulated wrist camera for the app (`rcfc.app.sources.SimWristCamera`: MuJoCo
  render at the arm's current joints with a cat stand-in, or a schematic renderer
  without OpenGL), webcam camera, simulated and YOLO detectors behind one interface,
  MJPEG live view (`/stream.mjpg`, detection boxes while Find runs), Find My Cat job
  (`rcfc.app.find`: ready pose, sweep search, back-projection + `camera_look_at` aiming
  with discrete guarded moves, photo when within 64 px; 30 s limit), `POST /api/find`,
  `rcfc serve --camera sim|sim-lite|webcam|test` (MuJoCo backend by default when
  installed), `tools/find_trials.py`.

- 4C: phone app in `web/` (React + TypeScript + Vite, installable web app): Find, Live,
  Photos, photo viewer, Status; STOP in the top bar on every screen (WebSocket, HTTP
  fallback after 300 ms); connection dot, fault banner, toasts for photos/stops/faults;
  token from the QR-code URL or pasted. Served by `rcfc serve` at `/` (`--web-dir`).
  CI builds and typechecks it. Windows + iPhone setup and firewall steps in APP.md.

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
- 2026-12-16, 2D, Linux, MuJoCo 4.1.0: `uv run pytest` → 151 passed with meshes; 147
  passed, 4 skipped without them; 121 passed, 8 skipped without MuJoCo. Ruff clean.
  Checker vs MuJoCo mesh hulls over 20,000 random configurations: no missed collision
  (MuJoCo 2,596, ours 2,696 at zero margin = 3.9 % extra; the 2C capsules: 3,012 = 16 %).
  Every mesh piece inside its capsule (all clipped corners checked). Wrist image covered
  by the arm at the look-down pose: 27 / 5 / 0 % for 2 / 4 / 6 cm risers (simulated).

- 2026-12-17, 3A, Linux, Python 3.12.3, PyTorch 2.15 CPU, Ultralytics 8.4.244:
  `uv run pytest` → 169 passed, 4 skipped (meshes not fetched) with all extras; the CI
  set (sim + vision, no Ultralytics) → 169 passed, 4 skipped. Ruff clean. Detection on
  public photos, cloud CPU (4 vCPU), yolo26n, conf 0.25: COCO val2017 AP@0.5 0.866,
  precision 0.924, recall 0.847, 34 ms mean; Open Images validation AP@0.5 0.901,
  precision 0.886, recall 0.879, 37 ms mean. Full table in PERCEPTION.md.
  `rcfc detect --image`, `--video --track --save` run headless on real images; the live
  window and a real webcam were not tried (no camera in the cloud).
- 2026-12-17, 3B, Linux (SIMULATION ONLY, assumed detector model): `uv run pytest` →
  192 passed, 4 skipped (meshes not fetched), same with the CI set; ruff clean. Image Jacobian vs finite differences: rtol 1e-5. Latency
  experiment, 360 kinematic + 12 MuJoCo episodes of 60 s: with prediction, gain 6/s,
  the cat is within 64 px of the centre 93 / 84 / 79 % of the time at 0 / 0.2 / 0.3 s
  latency; without compensation 67 / 25 / 3 % (oscillation). MuJoCo subset agrees.

- 2026-12-17, 4A, Linux, Python 3.12.3: `uv run pytest` → 210 passed, 4 skipped (meshes
  not fetched); 15 app tests (auth, status, ready pose, stop mid-motion holds position,
  stop latency logged, photos, WebSocket stop). Ruff clean. `rcfc serve` started; health,
  capture and 401-without-token checked with curl. Not yet tried from a phone.

- 2026-12-17, 4B, Linux: `uv run pytest` → 217 passed, 4 skipped (meshes not fetched);
  7 new tests (schematic render, MJPEG framing, Find finds a cat to the side and photographs
  it through the guard, Stop cancels Find and nothing moves afterwards, fixed camera
  never moves the arm, timeout). MuJoCo wrist render checked under Xvfb (15 fps).
  SIMULATED Find trials, 20 per mode: found within 30 s 20/20 (simulation), 20/20
  (supervised), 16/20 (unattended, 25 % speed). Table in APP.md.

- 2026-12-17, 4C, Linux: `uv run pytest` → 219 passed, 4 skipped; `npm run build`
  (tsc + Vite) clean. End to end with `rcfc serve` (MuJoCo arm, MuJoCo wrist render under
  Xvfb) and headless Chromium emulating an iPhone 15 (Playwright): token from URL, Find →
  found in 5.6 s → toast and photo, gallery, viewer, STOP during Find (UI confirmation
  59 ms; server: command 15.5 ms, standstill 36 ms, simulated), status; no console
  errors. Not yet tried on a real iPhone or on Windows.

## Known issues and limitations

- PyTorch comes from PyPI in the lock file: CPU-only on Windows. The CUDA wheels need a
  manual reinstall and `uv run --no-sync` / an activated venv (DEVELOPMENT.md). Proper
  fix: add PyTorch's cu128 index to `pyproject.toml` and run `uv lock` on a machine that
  can reach download.pytorch.org.
- Detection is measured on public photos only: not our camera, lighting or cat, no GPU
  latency, no labelled video (PERCEPTION.md, "What is not measured yet").
- Ultralytics is AGPL-3.0; relevant to the still open licence choice.
- Visual servoing streams joint targets at 50 Hz outside `RobotArm`/`SafetyGuard` (in
  simulation only, with its own limit and collision checks). A streaming command in the
  interface, validated by the guard and backed by a watchdog, must be designed before
  the real arm servos (decision for Luke, Milestone 5).
- 3B results rest on an assumed detector model and a floor-bound cat; no search when the
  cat is lost (Milestone 6).
- Find My Cat aims with discrete moves (no streaming); in unattended mode (25 % speed) a
  cat on the far right side can take longer than 30 s (simulated 16/20). Search order
  could start towards where the cat was last seen.
- Phone app over plain HTTP: no offline mode (service workers need HTTPS), Web Share not
  available (save photos by long-press). iOS Home Screen apps ask for the token once.
- No license chosen yet.
- Mock motion is linear interpolation with no acceleration limit; smooth profiles and
  acceleration checks come in 2C.
- Joint limits and model parameters are vendor values, not yet verified on our arm; the
  sources disagree on the elbow and gripper ranges (HARDWARE.md). URDF link masses sum
  to about half the stated arm weight, so simulated dynamics are approximate. Servo
  gains in the model are assumed.
- Collision model covers the table plane, the base turret and upper arm vs forearm, built
  from Waveshare's meshes; parts the meshes lack (cables, the real camera bracket) and the
  cat or other obstacles are not modelled; environment assumed to be a flat table at the
  base.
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
| 2026-12-17 | Visual servoing: IBVS on the cat centre, floor-plane depth, latency compensation by prediction, gain 6/s | Proposed (3B, simulation) |
| 2026-12-17 | Cat detector: pretrained `yolo26n` (Ultralytics, AGPL-3.0), conf 0.25, no training; evaluated on COCO val2017 + Open Images | Proposed (3A) |
| 2026-12-17 | App backend: FastAPI + WebSocket + SQLite, one process; single shared token, generated once; plain HTTP on the home LAN | Proposed (4A) |
| 2026-12-17 | Find My Cat uses discrete guarded moves (look, then move); no joint streaming until its safety design is decided | Proposed (4B) |
| 2026-12-17 | Phone app: React + TS + Vite in `web/`, built and served by the Python server (one port); no service worker | Proposed (4C) |
| 2026-12-16 | Waveshare's meshes are downloaded at a pinned commit and never committed (no license file in `roarm_ws`); the MJCF keeps box shapes as fallback | Proposed (2D) |

## Next recommended task

**When the arm arrives:** the read-only checks in HARDWARE.md's arrival checklist, then
compare measured joint angles and TCP positions with `rcfc fk`.
**Decide** how streaming joint targets pass the safety layer (PERCEPTION.md, 3B).
**Luke:** run
`rcfc detect` on the laptop webcam with the cat, and `eval-detect --device cuda:0` for
GPU latency. **Milestone 5** once the arm is here: Waveshare backend
streaming the same trajectories. Choose the actual camera (FOV) and bracket.
