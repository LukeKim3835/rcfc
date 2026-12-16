"""Command-line entry point: ``rcfc <command>`` or ``python -m rcfc <command>``.

Commands:

* ``info``      show the resolved configuration and what it permits.
* ``mock-demo`` drive the mock arm through accepted, rejected and fault scenarios.
* ``check-env`` report Python, platform and optional dependencies (MuJoCo, OpenCV, PyTorch/CUDA).
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from collections.abc import Sequence

from rcfc import __version__
from rcfc.config import ConfigError, load_config
from rcfc.log import get_logger, setup_logging


def _cmd_info(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    log_path = setup_logging(config.logging)
    log = get_logger(__name__)
    log.info(
        "configuration loaded",
        extra={"data": {"mode": config.mode, "backend": config.robot.backend}},
    )

    actuation = "ENABLED" if config.physical_actuation_enabled else "disabled"
    rows = [
        ("rcfc", __version__),
        ("mode", config.mode),
        ("robot backend", config.robot.backend),
        ("physical actuation", actuation),
        ("serial port", config.robot.serial_port or "-"),
        ("data dir", config.paths.data_dir),
        ("log file", log_path or "-"),
    ]
    for label, value in rows:
        print(f"{label + ':':<20}{value}")
    return 0


def _cmd_mock_demo(args: argparse.Namespace) -> int:
    from rcfc.config import Config, LoggingConfig, OperationalMode
    from rcfc.robot.clock import FakeClock
    from rcfc.robot.errors import RobotError
    from rcfc.robot.mock import MockRobotArm
    from rcfc.safety.guard import SafetyGuard

    config = Config(mode=OperationalMode(args.mode))
    setup_logging(LoggingConfig(level="ERROR", directory=None))  # keep demo output readable
    clock = FakeClock()  # simulated time: the demo finishes instantly
    mock = MockRobotArm([j.to_limit() for j in config.robot.joints], clock=clock)
    arm = SafetyGuard(mock, config.mode)
    arm.connect()

    def show(label: str) -> None:
        status = arm.get_status()
        pos = ", ".join(f"{x:+.3f}" for x in arm.get_joint_positions())
        print(f"  t={clock.now():5.2f}s state={status.state:<6} q=[{pos}] rad  ({label})")

    def attempt(label: str, target: list[float], duration_s: float) -> None:
        print(f"> {label}: move_joints({target}, {duration_s} s)")
        try:
            arm.move_joints(target, duration_s)
            arm.wait_until_idle(timeout_s=duration_s + 1.0)
            show("accepted")
        except RobotError as exc:
            print(f"  REJECTED: {exc}")

    joints = arm.capabilities.joint_names
    policy = arm.policy
    print(f"mode={policy.mode}, velocity scale={policy.velocity_scale}, joints={joints}")
    print("NOTE: joint limits are placeholders, not RoArm-M2-S values.")
    k = 1.0 / policy.velocity_scale  # slower modes need longer durations for the same move
    show("connected; connect() never moves the arm")
    attempt("valid move", [0.2, 0.3, 0.5, 0.0], 2.0 * k)
    attempt("shoulder beyond its limit", [0.2, 2.0, 0.5, 0.0], 3.0)
    attempt("base too fast", [3.0, 0.3, 0.5, 0.0], 0.5)
    attempt("wrong number of joints", [0.0, 0.0], 1.0)

    print("> start a move, then inject a fault halfway")
    arm.move_joints([0.8, 0.3, 0.5, 0.0], 2.0 * k)
    clock.advance(1.0 * k)
    mock.inject_fault("demo", "simulated servo overload")
    show("fault: motion stopped where it was")
    attempt("move while in fault", [0.0, 0.0, 0.0, 0.0], 3.0)
    arm.clear_fault()
    show("fault cleared: no automatic homing, no resumed motion")
    attempt("new explicit command", [0.0, 0.0, 0.0, 0.0], 3.0 * k)
    t = arm.get_telemetry()
    print(
        f"telemetry: accepted={t.commands_accepted} rejected={t.commands_rejected} "
        f"faults={len(t.faults)}"
    )
    return 0


def _module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "installed"))


def _cmd_check_env(_args: argparse.Namespace) -> int:
    print(f"rcfc     {__version__}")
    print(f"python   {platform.python_version()} ({sys.executable})")
    print(f"platform {platform.platform()}")
    for label, module in [("pydantic", "pydantic"), ("mujoco", "mujoco"), ("opencv", "cv2")]:
        print(f"{label:<8} {_module_version(module) or 'not installed'}")

    torch_version = _module_version("torch")
    if torch_version is None:
        print("torch    not installed")
    else:
        import torch

        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
            print(f"torch    {torch_version} (CUDA {torch.version.cuda}, {device})")
        else:
            print(f"torch    {torch_version} (CUDA not available)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rcfc", description="RCFC: Robotic Companion for Cats")
    parser.add_argument("--version", action="version", version=f"rcfc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="show the resolved configuration")
    info.add_argument("-c", "--config", help="path to a TOML config file (default: $RCFC_CONFIG)")
    info.set_defaults(func=_cmd_info)

    demo = sub.add_parser("mock-demo", help="show the mock arm and safety checks in action")
    demo.add_argument(
        "--mode",
        default="simulation",
        choices=["simulation", "hardware_test", "supervised_interaction", "unattended_monitoring"],
        help="operational mode (changes the velocity limit)",
    )
    demo.set_defaults(func=_cmd_mock_demo)

    check_env = sub.add_parser("check-env", help="report Python and optional dependencies")
    check_env.set_defaults(func=_cmd_check_env)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
