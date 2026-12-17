# Phone app and backend (Milestone 4)

Quick start on Windows: [Running it](#running-it-windows-phone-on-the-same-wi-fi).

The phone talks to one Python process on the laptop (`rcfc serve`): a FastAPI server
with a JSON API, a WebSocket for live status and Stop, and photo storage in SQLite.
The robot side is the same guarded arm as everywhere else (`create_robot` →
`SafetyGuard`), so the app can't command anything the safety layer would refuse.

```text
 phone ── HTTP (JSON, photos) ─────────▶  rcfc.app.server (FastAPI)
       ◀─ WebSocket (status 5/s, events)       │
       ── WebSocket {"type": "stop"} ─▶        ▼
                                         rcfc.app.runtime.Runtime
                                          ├─ SafetyGuard(arm)   one lock, held per call
                                          ├─ camera thread      newest frame + JPEG
                                          ├─ monitor (50 Hz)    status cache, stop timing
                                          ├─ job thread         ready pose / Find My Cat
                                          │                     (one at a time)
                                          └─ Store              SQLite + data/photos/*.jpg
 phone ◀─ MJPEG /stream.mjpg (live view, detection boxes drawn while Find runs)
```

## Running it (Windows, phone on the same Wi-Fi)

One-time setup, PowerShell in the repository folder:

```powershell
winget install OpenJS.NodeJS.LTS        # Node.js, only needed to build the phone app
# open a new PowerShell window so `npm` is on PATH, then:
uv sync --extra sim --extra vision --extra app
cd web; npm install; npm run build; cd ..
```

Every time:

```powershell
uv run --no-sync rcfc serve
```

(`--no-sync` keeps a hand-installed CUDA PyTorch, see DEVELOPMENT.md; without the
`detect` extra plain `uv run rcfc serve` is fine.)

The server prints the phone URL with the token (`http://192.168.x.x:8000/?token=...`)
and a QR code. On the iPhone: open the Camera app, point it at the QR code, tap the link.
Safari opens the app and remembers the token. To get an app icon: Share → **Add to Home
Screen**. The Home Screen app has its own storage on iOS, so it asks for the token once:
paste the printed URL (or the token from `data/app/token.txt`).

**If the phone can't connect:**

1. The first time `rcfc serve` runs, Windows asks whether Python may accept connections.
   Tick **Private networks** and click **Allow**. If the dialog was dismissed, add the rule
   in an *administrator* PowerShell:

   ```powershell
   New-NetFirewallRule -DisplayName "RCFC app (TCP 8000)" -Direction Inbound `
     -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
   ```

2. The home Wi-Fi must be a *Private* network on the laptop: Settings → Network &
   internet → Wi-Fi → (your network) → Network profile type → **Private**
   (`Get-NetConnectionProfile` shows it). Public networks block incoming connections.
3. Phone and laptop on the same network, not a guest network (guest Wi-Fi usually isolates
   devices). Check from the laptop first: `http://127.0.0.1:8000/api/health`.
4. The laptop's address can change after a reboot (DHCP); the printed URL is always
   current. A DHCP reservation on the router keeps it fixed.

Keep the laptop awake while using the app (Settings → System → Power: never sleep on
power). Stop the server with Ctrl+C.

| Option | Default | Meaning |
| --- | --- | --- |
| `--camera` | `sim` | frame source, see below |
| `--backend` | config, else `mujoco` if installed | simulated arm backend: `mock` or `mujoco` |
| `--webcam-index` | `0` | with `--camera webcam` |
| `--web-dir` | `web/dist` | built phone app |
| `--host` | `0.0.0.0` | listen address; `127.0.0.1` = this computer only |
| `--port` | `8000` | TCP port |
| `-c` | `$RCFC_CONFIG` | config file (`[app]` section, see `configs/default.toml`) |

Real webcam with the real YOLO detector (arm stays still; Find waits for the cat and
photographs it): `uv sync --extra sim --extra detect --extra app`, then
`uv run --no-sync rcfc serve --camera webcam`.

## The phone app

`web/`: React + TypeScript + Vite, built to `web/dist` and served by `rcfc serve` at `/`
(one port for app, API and stream). An installable web app (manifest, icons, Home Screen
mode); no service worker, because browsers only allow those over HTTPS or on
`localhost`, so there is no offline mode.

![Find My Cat on an iPhone-sized screen (simulation)](images/app_find.png)

| Screen | What it does |
| --- | --- |
| **Find** (start screen) | live view, one "Find my cat" button, progress (searching / aiming / found), the photo when found |
| **Live** | live view (MJPEG) and "Take photo" |
| **Photos** | gallery, newest first; new photos appear by themselves |
| Photo viewer | full photo, when/how it was taken, detection confidence, delete; long-press to save |
| **Status** | arm state, backend, mode and speed limit, joint angles, fault + Clear fault, Ready pose, last stop with measured latency, camera, log out |

**STOP** is in the top bar on every screen, also over the photo viewer. It is sent over
the WebSocket; if the server hasn't confirmed it within 300 ms it is sent again over HTTP.
It pulses while the arm moves. A dot shows the connection (green = live status within
the last 2 s); a banner shows when the robot is unreachable or in fault. New photos,
stops (with standstill time) and faults appear as a toast on any screen.

Development with hot reload: `rcfc serve` in one terminal, `cd web; npm run dev` in
another, then open `http://<laptop>:5173/?token=...` (Vite forwards the API to port
8000).

![Gallery, photo viewer, after Stop, status (simulation)](images/app_screens.png)

### Cameras

| `--camera` | Frames | Detector | Find My Cat |
| --- | --- | --- | --- |
| `sim` (default) | MuJoCo render of the model's wrist camera at the arm's current joints, with a cat stand-in walking on the floor | simulated (projects the true cat box, adds misses/noise/false positives like 3A) | search, aim, photo |
| `sim-lite` | same camera model, schematic drawing (no OpenGL). `sim` falls back to it if the MuJoCo renderer can't start | simulated | search, aim, photo |
| `webcam` | a real webcam (not on the arm) | real YOLO from 3A (`detect` extra) | waits for a cat, photographs it; the arm doesn't move |
| `test` | moving test pattern | none | not available |

Everything from `sim`/`sim-lite` is simulation and is stored with `simulated = 1`.
The simulated cat follows `rcfc.sim.servo_sim.cat_path` (calmer settings, `APP_CAT`) in
wall-clock time and starts off to the side so the camera has to search.

## Find My Cat

`rcfc.app.find.FindMyCat`, started with `POST /api/find`. A *look, then move* loop:

1. Ready pose.
2. **Search:** watch for 0.8 s; a cat counts when the 3B `TargetSelector` confirms it in
   3 consecutive frames. Otherwise turn the base to the next scan angle: a sweep to the
   left in 0.6 rad steps up to 3.0 rad, then to the right (the camera sees about
   1.3 rad horizontally, so neighbouring views overlap by half).
3. **Aim:** back-project the detection's centre to a floor point with the joint angles
   *at capture time* (cat centre assumed 0.12 m above the floor), then
   `camera_look_at` at the current distance and move there. If IK fails or the guard
   refuses the pose, turn the base only.
4. **Photo** when the cat is within 64 px of the image centre (the 3B "centred" radius).
   Give up after 30 s (the MVP criterion, REQUIREMENTS.md).

Every move is a normal guarded `move_joints` (mode speed, limits, collisions) and is
cancelled by Stop. Joint targets are *not* streamed: continuous visual servoing on the
real arm still needs the streaming-command design (PERCEPTION.md, 3B). Discrete moves
are slower than servoing but need nothing new from the safety layer.

With `--camera webcam` steps 1–3 are skipped (the webcam isn't on the arm).

### Simulated results

`tools/find_trials.py` runs Find N times (MuJoCo arm, `sim-lite` camera, simulated cat and
detector, real time; new cat start position anywhere within ±92° and 0.7–1.4 m, new path
and detector noise per trial). **Simulation only**; the cat model and detector are
assumptions, not measurements.

| Mode (speed limit) | Found within 30 s | Median time | Slowest found | Median final offset |
| --- | --- | --- | --- | --- |
| simulation (100 %) | 20 / 20 | 7.5 s | 21.9 s | 15 px |
| supervised_interaction (50 %) | 20 / 20 | 5.9 s | 29.3 s | 15 px |
| unattended_monitoring (25 %) | 16 / 20 | 8.0 s | 27.2 s | 17 px |

2026-12-17, Linux cloud VM (4 vCPU, the three modes run at the same time), seeds 0–19,
raw results in `docs/results/4b/find_trials_<mode>.json`. The misses in unattended mode
are cats on the right: the sweep goes left first, and at 25 % speed the long move back
to the right side doesn't fit in 30 s. The times vary mostly with where the cat starts
relative to the sweep, not with the speed limit.

## Safety rules in the app

* Every motion goes through `SafetyGuard` (mode policy, joint limits, velocity,
  collisions). App moves use 80 % of the mode's velocity limit
  (`runtime.VELOCITY_MARGIN`).
* **Stop** (`POST /api/stop` or `{"type": "stop"}` on the WebSocket) cancels the running
  job and calls `arm.stop()`. It never waits for the job: the job holds the arm lock only
  for single backend calls. A job checks its cancel flag *inside* the lock just before
  each command, so no motion can start after a Stop.
* After Stop nothing moves until the next explicit command. No retry, resume or homing.
* A failed job (rejected command, fault, timeout) stops the arm.
* Stop latency is measured: `command_ms` (Stop request → `arm.stop()` returned) and
  `standstill_ms` (→ all joint speeds below 0.05 rad/s, 20 ms resolution). Both are in the
  `stop` events in SQLite (for Milestone 9) and shown in the app. On the simulated
  backends these are software numbers only; the real arm's stop time is measured in
  Milestone 5.

## Security

Home LAN only, by design (docs/REQUIREMENTS.md). Never forward the port on the router.

* One shared token. Order: `$RCFC_APP_TOKEN`, `[app] token`, else
  `data/app/token.txt`, created randomly on the first run. Delete that file to revoke
  every phone.
* Sent as `Authorization: Bearer <token>`, or `?token=` where a browser can't set
  headers (`<img>`, WebSocket). The access log is off so URLs with tokens aren't logged.
* Plain HTTP: anyone who can sniff the Wi-Fi can read the token. Acceptable on a home
  WPA2/WPA3 network for this project; HTTPS/VPN is a stretch goal.

## API

All routes except `/api/health` need the token.

| Method | Path | Does |
| --- | --- | --- |
| GET | `/api/health` | `{"ok": true}` (no token) |
| GET | `/api/status` | mode, arm state/joints/fault, policy, job, camera, photo count, last stop |
| GET | `/api/events?kind=&limit=` | event log (stops, jobs, faults, server start/stop) |
| POST | `/api/stop` | stop now (see above) |
| POST | `/api/clear-fault` | acknowledge a fault (never moves) |
| POST | `/api/ready-pose` | job: move to the watch pose (forearm level, camera 15° down) |
| POST | `/api/find` | job: Find My Cat (progress in `job` events) |
| GET | `/stream.mjpg?token=` | MJPEG live view (`?fps=`, `?frames=` optional) |
| POST | `/api/capture` | save the newest frame as a photo |
| GET | `/api/photos?limit=&before_id=` | photos, newest first |
| GET | `/api/photos/{id}` | one photo's metadata |
| GET | `/api/photos/{id}/image` | the JPEG |
| DELETE | `/api/photos/{id}` | delete a photo |
| GET | `/api/frame.jpg` | newest camera frame |
| WS | `/ws?token=` | see below |

A second job while one runs gets `409`. WebSocket messages, server → phone:
`status` (every 0.2 s, same body as `/api/status`), `stop`, `stopped` (with
`standstill_ms`), `job`, `photo`, `photo_deleted`, `fault`, `fault_cleared`, `pong`.
Phone → server: `{"type": "stop"}`, `{"type": "ping", "id": ...}`.

## Storage

`data/app/rcfc.sqlite3` (tables `photos`, `events`, schema in `rcfc.app.store`) and
`data/photos/<date>-<time>-<id>.jpg`. `data/` is git-ignored.
