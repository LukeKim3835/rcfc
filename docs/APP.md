# Phone app and backend (Milestone 4)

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
                                          ├─ job thread         ready pose (one at a time)
                                          └─ Store              SQLite + data/photos/*.jpg
```

## Running it

Windows (PowerShell, in the repository folder):

```powershell
uv sync --extra sim --extra vision --extra app
uv run rcfc serve
```

The server prints a URL with the token for the phone (and a QR code). Open
`http://127.0.0.1:8000/api/status?token=...` in a browser on the laptop to check it.

| Option | Default | Meaning |
| --- | --- | --- |
| `--camera` | `test` | frame source: `test` = moving test pattern |
| `--backend` | config (`mock`) | simulated arm backend: `mock` or `mujoco` |
| `--host` | `0.0.0.0` | listen address; `127.0.0.1` = this computer only |
| `--port` | `8000` | TCP port |
| `-c` | `$RCFC_CONFIG` | config file (`[app]` section, see `configs/default.toml`) |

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
