"""Command-line entry point: ``rcfc <command>`` or ``python -m rcfc <command>``.

Commands:

* ``info``      show the resolved configuration and what it permits.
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

    check_env = sub.add_parser("check-env", help="report Python and optional dependencies")
    check_env.set_defaults(func=_cmd_check_env)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
