"""Command-line entry point: ``rcfc <command>`` or ``python -m rcfc <command>``.

Commands:

* ``info``      show the resolved configuration and what it permits.
* ``mock-demo`` drive the mock arm through accepted, rejected and fault scenarios.
* ``sim-demo``  move the MuJoCo RoArm-M2-S model through a short sequence
                (``--view`` opens the MuJoCo viewer and runs in real time).
* ``fk``        forward kinematics: joint angles -> TCP and camera pose.
* ``ik``        inverse kinematics: TCP position -> every joint solution, and which are
                within the joint limits.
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
    print("NOTE: joint limits are RoArm-M2-S vendor values, not yet verified on our arm.")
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


# Poses for sim-demo (rad): base, shoulder, elbow, gripper.
_SIM_DEMO_SEQUENCE: tuple[tuple[str, tuple[float, float, float, float], float], ...] = (
    ("firmware init pose", (0.0, 0.0, 1.5708, 0.0), 2.0),
    ("turn left, open gripper", (1.2, 0.0, 1.5708, 1.2), 2.0),
    ("lean forward, reach down", (1.2, 0.6, 1.9, 1.2), 2.0),
    ("turn right, look up", (-1.2, -0.3, 0.9, 0.0), 3.0),
    ("fold into the table (the safety guard must refuse)", (0.0, 1.5708, 2.95, 0.0), 2.0),
    ("back to init", (0.0, 0.0, 1.5708, 0.0), 3.0),
)


def _cmd_sim_demo(args: argparse.Namespace) -> int:
    try:
        import mujoco
    except ImportError:
        print("error: MuJoCo is not installed; run: uv sync --extra sim", file=sys.stderr)
        return 2
    import contextlib
    import time

    from rcfc.config import Config, LoggingConfig, RobotBackend, RobotConfig
    from rcfc.robot.clock import FakeClock, SystemClock
    from rcfc.robot.collision import CollisionChecker
    from rcfc.robot.errors import CommandRejectedError, RobotError, RobotFaultError
    from rcfc.robot.types import ArmState
    from rcfc.safety.guard import SafetyGuard
    from rcfc.sim.arm import MuJoCoRobotArm

    setup_logging(LoggingConfig(level="ERROR", directory=None))
    config = Config(robot=RobotConfig(backend=RobotBackend.MUJOCO))
    clock = SystemClock() if args.view else FakeClock()
    sim = MuJoCoRobotArm(
        [j.to_limit() for j in config.robot.joints], initial_rad=(0, 0, 1.5708, 0), clock=clock
    )
    arm = SafetyGuard(sim, config.mode, collision_checker=CollisionChecker())
    variant = "official meshes" if sim.model.nmesh else "bounding boxes (run: rcfc fetch-meshes)"
    print(f"model: RoArm-M2-S, {variant}")

    viewer = None
    if args.view:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)

    def locked() -> contextlib.AbstractContextManager[object]:
        """The viewer renders from another thread: hold its lock while physics steps."""
        return viewer.lock() if viewer is not None else contextlib.nullcontext()

    def state() -> ArmState:
        with locked():
            return arm.get_status().state

    def wait(timeout_s: float) -> None:
        """Block until idle, keeping the viewer (if any) in step with the simulation."""
        deadline = clock.now() + timeout_s
        while state() is ArmState.MOVING and clock.now() < deadline:
            if viewer is not None:
                if not viewer.is_running():
                    raise KeyboardInterrupt
                viewer.sync()
                time.sleep(0.01)
            else:
                clock.sleep(0.01)
        with locked():
            arm.wait_until_idle(timeout_s=0.0)

    print("MuJoCo RoArm-M2-S demo (simulated; not real-world results)")
    print("joint limits: RoArm-M2-S vendor values, not yet verified on our arm")
    arm.connect()
    t_start = clock.now()
    try:
        for label, target, duration in _SIM_DEMO_SEQUENCE:
            if state() is ArmState.FAULT:
                arm.clear_fault()
            try:
                with locked():
                    arm.move_joints(target, duration)
                wait(duration + 2.0)
                result = "reached"
            except CommandRejectedError as exc:
                result = f"REJECTED: {'; '.join(exc.reasons)}"
            except RobotFaultError as exc:
                result = f"FAULT: {exc}"
            except RobotError as exc:
                result = f"NOT DONE: {exc}"
            q = ", ".join(f"{x:+.3f}" for x in arm.get_joint_positions())
            x, y, z = sim.tcp_position()
            print(f"- {label}: {result}")
            t = clock.now() - t_start
            print(f"    q=[{q}] rad  tcp=({x:+.3f}, {y:+.3f}, {z:+.3f}) m  t={t:.2f}s")
        if viewer is not None:
            print("Close the viewer window to exit.")
            while viewer.is_running():
                with locked():
                    sim.sync()
                viewer.sync()
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        arm.disconnect()
        if viewer is not None:
            viewer.close()
    return 0


def _cmd_sim_view(args: argparse.Namespace) -> int:
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("error: MuJoCo is not installed; run: uv sync --extra sim", file=sys.stderr)
        return 2
    from rcfc.sim.model import load_model

    model = load_model(meshes=False if args.boxes else None)
    data = mujoco.MjData(model)
    init = (0.0, 0.0, 1.5708, 0.0)  # firmware init pose: forearm horizontal, gripper closed
    data.qpos[:4] = init
    data.ctrl[:4] = init  # position servos hold the pose until a slider moves
    mujoco.mj_forward(model, data)
    variant = "official meshes" if model.nmesh else "bounding boxes (run: rcfc fetch-meshes)"
    print(f"MuJoCo viewer: RoArm-M2-S, {variant} (simulated)")
    print("Right panel > Control: drag base / shoulder / elbow / gripper (radians).")
    print("Left panel > Rendering > Camera: 'wrist_camera' shows the wrist view. Close to exit.")
    print("No collision checks here: sliders drive the simulated servos directly.")
    mujoco.viewer.launch(model, data)
    return 0


def _cmd_fk(args: argparse.Namespace) -> int:
    import numpy as np

    from rcfc.robot import kinematics as kin

    q = (args.base, args.shoulder, args.elbow)
    frames = kin.forward_kinematics(q)
    np.set_printoptions(precision=4, suppress=True)
    print(f"q (base, shoulder, elbow) = {q} rad")
    print(f"tcp position    = {frames.tcp[:3, 3]} m")
    print(f"camera position = {frames.camera[:3, 3]} m")
    print(f"camera optical axis (+z) = {frames.camera[:3, 2]}")
    print("Jacobian dTCP/dq (m/rad):")
    print(kin.position_jacobian(q))
    return 0


def _cmd_ik(args: argparse.Namespace) -> int:
    from rcfc.config import Config
    from rcfc.robot import kinematics as kin

    limits = [j.to_limit() for j in Config().robot.joints]
    target = (args.x, args.y, args.z)
    solutions = kin.ik_tcp_analytic(target)
    print(f"target {target} m: {len(solutions)} analytical solution(s)")
    for q in solutions:
        ok = "within limits" if kin.within_limits(q, limits) else "outside limits"
        angles = ", ".join(f"{v:+.4f}" for v in q)
        print(f"  (base, shoulder, elbow) = ({angles}) rad  {ok}")
    if not any(kin.within_limits(q, limits) for q in solutions):
        print("no reachable solution within the joint limits")
        return 1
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

    from rcfc.sim.meshes import default_mesh_dir, missing_or_modified

    missing = missing_or_modified()
    meshes = "verified" if not missing else f"{len(missing)} missing (run: rcfc fetch-meshes)"
    print(f"meshes   {meshes} ({default_mesh_dir()})")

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


def _cmd_fetch_meshes(args: argparse.Namespace) -> int:
    from pathlib import Path

    from rcfc.sim.meshes import ROARM_WS_COMMIT, default_mesh_dir, fetch_meshes

    mesh_dir = Path(args.dir) if args.dir else default_mesh_dir()
    print(f"official RoArm-M2 meshes: waveshareteam/roarm_ws @ {ROARM_WS_COMMIT[:7]}")
    try:
        written = fetch_meshes(mesh_dir)
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"  downloaded {path.name}")
    print(f"all meshes present and verified in {mesh_dir}")
    print("they are not part of this repository (no license); do not commit them")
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

    sim_demo = sub.add_parser("sim-demo", help="move the MuJoCo arm model through a sequence")
    sim_demo.add_argument(
        "--view", action="store_true", help="open the MuJoCo viewer and run in real time"
    )
    sim_demo.set_defaults(func=_cmd_sim_demo)

    sim_view = sub.add_parser(
        "sim-view", help="open the MuJoCo viewer and move the arm model with sliders"
    )
    sim_view.add_argument(
        "--boxes", action="store_true", help="use the box model even if meshes are fetched"
    )
    sim_view.set_defaults(func=_cmd_sim_view)

    fk = sub.add_parser("fk", help="forward kinematics for (base, shoulder, elbow) in rad")
    for name in ("base", "shoulder", "elbow"):
        fk.add_argument(name, type=float)
    fk.set_defaults(func=_cmd_fk)

    ik = sub.add_parser("ik", help="inverse kinematics for a TCP position x y z in m")
    for name in ("x", "y", "z"):
        ik.add_argument(name, type=float)
    ik.set_defaults(func=_cmd_ik)

    fetch = sub.add_parser(
        "fetch-meshes", help="download the official arm meshes (pinned commit, SHA-256 checked)"
    )
    fetch.add_argument("--dir", help="target folder (default: $RCFC_MESH_DIR or data/meshes)")
    fetch.set_defaults(func=_cmd_fetch_meshes)

    check_env = sub.add_parser("check-env", help="report Python and optional dependencies")
    check_env.set_defaults(func=_cmd_check_env)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
