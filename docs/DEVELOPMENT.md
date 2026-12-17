# Development

## Environment

Main machine: Windows laptop (RTX 5060), PowerShell, native Python — no WSL2, because
USB serial and camera access are simpler natively. ROS 2 (future work) would add WSL2 or
Ubuntu only when needed. CI runs on Ubuntu and Windows.

| Tool | Version | Notes |
| --- | --- | --- |
| Python | 3.12 | From python.org (`winget install Python.Python.3.12`) |
| uv | latest | Creates `.venv`, installs from `uv.lock` |
| Git | latest | |
| NVIDIA driver | recent | Needed for CUDA 12.8 (Blackwell GPUs) |

Windows note: Smart App Control blocked uv-managed Python and `mujoco.dll` on the main
machine and was turned off. If you see `WinError 4551`, this is the cause.

## Setup

```powershell
git clone https://github.com/lukekim3835/rcfc.git
cd rcfc
uv sync                    # core + dev tools into .venv
uv run rcfc check-env
```

Optional extras:

```powershell
uv sync --extra sim                  # MuJoCo
uv sync --extra vision               # OpenCV
uv sync --extra sim --extra vision   # both
uv sync --extra sim --extra detect   # MuJoCo + cat detection (Ultralytics, PyTorch, OpenCV)
```

`uv sync` makes `.venv` match `uv.lock` exactly. The `detect` extra locks PyTorch from
PyPI, which is a CUDA build on Linux but **CPU-only on Windows**. The CUDA wheels for the
RTX 5060 (Blackwell, CUDA 12.8+) come from PyTorch's own index, which could not be added
to the lock file yet (the cloud sessions that write the lock cannot reach it). Until
then, replace the CPU wheel after syncing and keep uv from syncing it back:

```powershell
uv sync --extra sim --extra detect
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\activate          # then run commands without `uv run`:
rcfc check-env                   # should report CUDA and the GPU name
rcfc detect --webcam
```

`uv run` syncs with the lock file before running and can put the CPU wheel back; use the
activated environment or `uv run --no-sync ...`. CPU-only also works (about 30–40 ms per frame for
`yolo26n` on a 4-core cloud CPU, see PERCEPTION.md), just slower.

## Everyday commands

```powershell
uv run pytest                        # all tests
uv run pytest tests/test_config.py   # one file
uv run ruff check .                  # lint
uv run ruff check . --fix            # lint with automatic fixes
uv run ruff format .                 # format
uv run rcfc info                     # resolved configuration
uv run rcfc info --config configs/local.toml
uv add <package>                     # add a dependency (updates uv.lock)
```

## Simulation (MuJoCo)

```powershell
uv sync --extra sim
uv run rcfc fetch-meshes      # once: official arm meshes (pinned commit, SHA-256 checked)
uv run rcfc sim-demo          # headless, simulated time: prints poses and TCP positions
uv run rcfc sim-demo --view   # opens the MuJoCo viewer, real time; close the window to exit
uv run rcfc sim-view          # free play: move the joints with sliders (meshes if fetched)
uv run python tools/check_mjcf_against_urdf.py   # model vs official URDF (needs internet)
uv run --with pillow python tools/render_model.py   # re-render docs/images (Linux: MUJOCO_GL=egl)
uv run --with matplotlib python tools/plot_workspace.py   # docs/images/workspace.png
uv run --with matplotlib python tools/plot_motion.py      # docs/images/motion.png
uv run --with scipy python tools/fit_collision_capsules.py --write   # refit collision capsules
uv run rcfc fk 0 0 1.5708        # forward kinematics
uv run rcfc ik 0.3 0.1 0.2       # inverse kinematics (all solutions, limit check)
```

In `sim-view`, open the *Control* panel on the right and drag the actuator sliders
(targets for the simulated position servos, in radians); the arm starts in the firmware
init pose. Pick `wrist_camera` under *Rendering > Camera* (or press `]`) for the wrist
view. Sliders bypass the safety guard, so nothing stops the model from folding into the
table there; `sim-demo` shows guarded motion. On macOS, `--view` needs `mjpython` instead of `python` (MuJoCo requirement).
`sim-view`, `sim-demo`, the tools and the tests use `rcfc.sim.model.load_model`, which uses
the meshes when they have been fetched (`sim-view --boxes` forces the box model). Opening
the MJCF file directly (`python -m mujoco.viewer --mjcf src/rcfc/sim/models/roarm_m2s.xml`)
always shows the boxes.

**Meshes and licensing.** Waveshare's `roarm_ws` repository has no license file, so the
STL files are not ours to redistribute. `rcfc fetch-meshes` downloads them into
`data/meshes/roarm_m2/` (git-ignored; override with `RCFC_MESH_DIR`). Never commit them.
Without them everything still works with the box model; the mesh-based tests are skipped.

Note: `uv sync` without `--extra sim` removes MuJoCo again; use `uv run --extra sim ...`
or always sync with the extra.

## Configuration

`configs/default.toml` documents every option and matches the built-in defaults. For
local settings, copy it to `configs/local.toml` (git-ignored) and pass it with
`--config`, or set `RCFC_CONFIG`. See [SAFETY.md](SAFETY.md) before enabling hardware.

## Logs and data

- `runs/logs/<run_id>.jsonl`: structured logs, one JSON object per line (git-ignored).
- `data/`: photos and experiment outputs (git-ignored).

## Workflow

- One branch and pull request per milestone (or smaller). CI must pass before merging.
- Small, meaningful commits with English messages.
- Update `docs/PROGRESS.md` at the end of each milestone.
- Tests needing hardware: `@pytest.mark.hardware` (excluded from CI). Tests needing MuJoCo:
  `@pytest.mark.sim`.
