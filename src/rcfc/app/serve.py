"""``rcfc serve``: build the runtime from the configuration and run Uvicorn."""

from __future__ import annotations

import socket
from dataclasses import dataclass
from typing import Any

from rcfc.app.auth import resolve_token
from rcfc.app.camera import Camera, SyntheticCamera
from rcfc.app.runtime import Runtime
from rcfc.app.store import Store
from rcfc.config import Config, RobotBackend
from rcfc.log import get_logger
from rcfc.robot.factory import create_robot

log = get_logger(__name__)

CAMERA_KINDS = ("sim", "sim-lite", "webcam", "test")


@dataclass(frozen=True)
class ServeOptions:
    # sim: MuJoCo-rendered wrist camera + simulated cat (falls back to sim-lite);
    # sim-lite: schematic render, no OpenGL; webcam: a real webcam + YOLO; test: pattern.
    camera: str = "sim"
    backend: str | None = None  # override the config's robot backend (mock | mujoco)
    host: str | None = None
    port: int | None = None
    webcam_index: int = 0
    web_dir: str | None = None  # built phone app; default: web/dist in the repository


def resolve_backend(config: Config, override: str | None) -> Config:
    """The configured backend, or ``override`` (simulated backends only).

    With neither, a config that doesn't choose a backend gets ``mujoco`` when MuJoCo is
    installed (realistic servo lag in the app), else ``mock``."""
    if override is None:
        if "backend" in config.robot.model_fields_set:
            return config
        try:
            import mujoco  # noqa: F401
        except ImportError:
            return config
        override = "mujoco"
    backend = RobotBackend(override)
    if backend.is_physical:
        raise ValueError("--backend only selects simulated backends; configure hardware in TOML")
    robot = config.robot.model_copy(update={"backend": backend})
    return Config.model_validate({**config.model_dump(), "robot": robot.model_dump()})


def build_camera(kind: str, runtime_joints: Any, config: Config, webcam_index: int = 0) -> Camera:
    quality = config.app.jpeg_quality
    if kind == "test":
        return SyntheticCamera(jpeg_quality=quality, joints=runtime_joints)
    if kind in ("sim", "sim-lite"):
        from rcfc.app.sources import SimWristCamera

        renderer = "mujoco" if kind == "sim" else "lite"
        if renderer == "mujoco":
            try:
                import mujoco  # noqa: F401
            except ImportError:
                log.warning("MuJoCo not installed: schematic sim camera (uv sync --extra sim)")
                renderer = "lite"
        return SimWristCamera(runtime_joints, renderer=renderer, jpeg_quality=quality)
    if kind == "webcam":
        from rcfc.app.sources import WebcamCamera

        return WebcamCamera(webcam_index, jpeg_quality=quality)
    raise ValueError(f"unknown camera '{kind}' (choose from {', '.join(CAMERA_KINDS)})")


def build_runtime(config: Config, options: ServeOptions) -> Runtime:
    config = resolve_backend(config, options.backend)
    arm = create_robot(config)  # always wrapped in the SafetyGuard
    store = Store(config.paths.data_dir)
    holder: dict[str, Runtime] = {}
    camera = build_camera(
        options.camera, lambda: holder["rt"].joint_positions(), config, options.webcam_index
    )
    runtime = Runtime(arm, camera, store, config.mode)
    holder["rt"] = runtime
    runtime.finder = build_finder(runtime, camera, config)
    return runtime


def build_finder(runtime: Runtime, camera: Camera, config: Config) -> Any:
    """Find My Cat with the detector that fits the camera (None for the test pattern)."""
    from rcfc.app.find import FindMyCat

    if camera.simulated and hasattr(camera, "intrinsics"):
        from rcfc.app.detection import SimulatedCatDetector

        intr = camera.intrinsics  # type: ignore[attr-defined]
        return FindMyCat(runtime, SimulatedCatDetector(intr), intr)
    if not camera.simulated:
        from rcfc.app.detection import YoloFrameDetector

        return FindMyCat(runtime, YoloFrameDetector(config.perception))
    return None


def lan_addresses() -> list[str]:
    """Best guess at this computer's LAN IPv4 address(es), for the phone URL."""
    found: list[str] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            # No packet is sent: connecting a UDP socket only picks the outgoing interface.
            s.connect(("10.255.255.255", 1))
            found.append(s.getsockname()[0])
        except OSError:
            pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
    except OSError:
        pass
    return found


def print_connect_info(host: str, port: int, token: str, token_source: str) -> None:
    print()
    print("RCFC app server")
    print(f"  token from: {token_source}")
    if host in ("0.0.0.0", "::"):
        urls = [f"http://{ip}:{port}/?token={token}" for ip in lan_addresses()]
    else:
        urls = [f"http://{host}:{port}/?token={token}"]
    if not urls:
        print("  could not find this computer's LAN address; use `ipconfig` to look it up")
    for url in urls:
        print(f"  phone (same Wi-Fi): {url}")
    print(f"  this computer:      http://127.0.0.1:{port}/?token={token}")
    if urls:
        try:
            import segno

            print("\nScan with the phone camera:")
            segno.make(urls[0], error="l").terminal(compact=True)
        except Exception:  # QR code is a convenience only
            pass
    print("Keep the token private: anyone with it on your Wi-Fi can control the arm.\n")


def serve(config: Config, options: ServeOptions) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("the app server needs the 'app' extra: uv sync --extra app") from exc
    from pathlib import Path

    from rcfc.app.server import create_app, default_web_dir

    token, source = resolve_token(config.app.token, config.paths.data_dir)
    runtime = build_runtime(config, options)
    web_dir = Path(options.web_dir) if options.web_dir else default_web_dir()
    if not (web_dir / "index.html").is_file():
        print(
            f"note: phone app not built ({web_dir}); run `npm install` and `npm run build` in web/"
        )
    app = create_app(runtime, token, web_dir=web_dir)
    host = options.host or config.app.host
    port = options.port or config.app.port
    print_connect_info(host, port, token, source)
    # access_log off: request URLs can carry the token (?token=...).
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="warning")
