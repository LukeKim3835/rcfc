"""Command-line entry point: ``rcfc <command>`` or ``python -m rcfc <command>``.

Commands:

* ``info``      show the resolved configuration and what it permits.
* ``mock-demo`` drive the mock arm through accepted, rejected and fault scenarios.
* ``sim-demo``  move the MuJoCo RoArm-M2-S model through a short sequence
                (``--view`` opens the MuJoCo viewer and runs in real time).
* ``fk``        forward kinematics: joint angles -> TCP and camera pose.
* ``ik``        inverse kinematics: TCP position -> every joint solution, and which are
                within the joint limits.
* ``detect``    cat detection (pretrained YOLO) on a webcam, video or images, with a
                live view; ``--track`` adds ByteTrack ids (needs the ``detect`` extra).
* ``eval-detect`` precision/recall/AP/latency of the detector on an evaluation set built
                by ``tools/build_detection_eval_sets.py``.
* ``servo-sim`` simulated visual servoing: a cat walks, the wrist camera sees it through
                a simulated detector with injected latency, the arm follows (3B).
* ``serve``     the phone app backend: HTTP/WebSocket API, live view, photos (Milestone 4;
                needs the ``app`` and ``vision`` extras). See docs/APP.md.
* ``check-env`` report Python, platform and optional dependencies (MuJoCo, OpenCV, PyTorch/CUDA).
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from collections.abc import Sequence

from rcfc import __version__
from rcfc.config import ConfigError, LoggingConfig, load_config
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
    for label, module in [
        ("pydantic", "pydantic"),
        ("mujoco", "mujoco"),
        ("opencv", "cv2"),
        ("yolo", "ultralytics"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
    ]:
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


def _perception_config(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    """The [perception] section of the config file, with command-line overrides."""
    config = load_config(args.config).perception
    updates = {
        "model": args.model,
        "confidence_threshold": args.conf,
        "device": args.device,
        "image_size": args.imgsz,
    }
    return config.model_validate(
        config.model_dump() | {k: v for k, v in updates.items() if v is not None}
    )


def _make_detector(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from rcfc.perception.detector import YoloCatDetector

    return YoloCatDetector(_perception_config(args))


def _cmd_detect(args: argparse.Namespace) -> int:
    import time
    from pathlib import Path

    from rcfc.perception.evaluation import LatencyStats
    from rcfc.perception.sources import open_source

    setup_logging(load_config(args.config).logging)
    webcam = args.webcam
    if webcam is None and args.video is None and args.image is None:
        webcam = 0
    try:
        detector = _make_detector(args)
        source = open_source(
            webcam=webcam, video=args.video, image=args.image, width=args.width, height=args.height
        )
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    show = not args.no_show
    if show:
        import cv2

        from rcfc.perception.overlay import draw_detections

    writer = None
    latencies: list[float] = []
    frames_with_cat = 0
    print(f"source: {source.description}; model {detector.config.model} on {detector.device}")
    print("press q or Esc in the window to quit" if show else "Ctrl+C to stop")
    start = time.perf_counter()
    n = 0
    try:
        with source:
            for frame in source:
                dets = detector.track(frame.image) if args.track else detector.detect(frame.image)
                timing = detector.last_timing
                assert timing is not None
                if n >= 3:  # the first calls include CUDA/cuDNN warm-up
                    latencies.append(timing.total_ms)
                frames_with_cat += bool(dets)
                n += 1
                if args.image or args.verbose:
                    boxes = "; ".join(
                        f"{d.label}{'' if d.track_id is None else ' #' + str(d.track_id)} "
                        f"{d.confidence:.2f} [{d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f}]"
                        for d in dets
                    )
                    label = frame.name or f"frame {frame.index}"
                    print(f"{label}: {len(dets)} cat(s) {boxes} ({timing.total_ms:.1f} ms)")
                if show or args.save:
                    from rcfc.perception.overlay import draw_detections

                    status = f"{timing.total_ms:.0f} ms  {len(dets)} cat(s)"
                    view = draw_detections(frame.image, dets, status)
                    if args.save:
                        writer = _write_frame(writer, Path(args.save), view, source)
                    if show:
                        cv2.imshow("rcfc detect", view)
                        delay = 0 if args.image else 1
                        if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                            break
                if args.max_frames and n >= args.max_frames:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print(f"{n} frames in {elapsed:.1f} s ({n / max(elapsed, 1e-9):.1f} FPS overall)")
    print(f"frames with a cat: {frames_with_cat}/{n}")
    if latencies:
        print(f"detector latency: {LatencyStats.from_samples(latencies)}")
    if args.save:
        print(f"saved {args.save}")
    return 0


def _write_frame(writer, path, image, source):  # type: ignore[no-untyped-def]
    import cv2

    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = image.shape[:2]
        fps = getattr(source, "fps", None) or 15.0
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    writer.write(image)
    return writer


def _cmd_eval_detect(args: argparse.Namespace) -> int:
    import datetime as dt
    from pathlib import Path

    import cv2

    from rcfc.perception.benchmark import LOW_CONFIDENCE, environment, run_benchmark, write_report
    from rcfc.perception.datasets import EvalSet

    setup_logging(LoggingConfig(level="WARNING", directory=None))
    try:
        evalset = EvalSet.load(Path(args.manifest))
        detector = _make_detector(args)
    except (ConfigError, RuntimeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    threshold = detector.config.confidence_threshold

    def read(path: Path):  # type: ignore[no-untyped-def]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"could not read {path}")
        return image

    def timing() -> tuple[float, float | None]:
        t = detector.last_timing
        assert t is not None
        return t.total_ms, t.inference_ms

    def progress(i: int, total: int) -> None:
        if i % 100 == 0 or i == total:
            print(f"  {i}/{total} images", file=sys.stderr)

    print(f"{evalset.name}: {evalset.counts()}")
    print(f"model {detector.config.model} on {detector.device}, imgsz {detector.config.image_size}")
    result = run_benchmark(
        evalset,
        lambda img: detector.detect(img, confidence=LOW_CONFIDENCE),
        read_image=read,
        timing=timing,
        progress=progress,
    )
    summary = result.summary(threshold)
    op, best = summary["at_threshold"], summary["best_f1"]
    print(f"AP@0.5: {summary['ap50']:.3f}")
    for name, p in (
        (f"conf >= {threshold:.2f}", op),
        (f"best F1 (conf >= {best['threshold']:.2f})", best),
    ):
        print(
            f"{name}: precision {p['precision']:.3f}, recall {p['recall']:.3f}, F1 {p['f1']:.3f} "
            f"(TP {p['tp']}, FP {p['fp']}, FN {p['fn']}); images with a cat found "
            f"{p['images_with_cat_found']}/{p['images_with_cat']}, false alarms on cat-free "
            f"images {p['images_without_cat_false_alarm']}/{p['images_without_cat']}"
        )
    for tag, rate in summary["false_alarm_rate_by_tag"].items():
        print(f"  false-alarm rate on {tag} images at conf >= {threshold:.2f}: {rate:.3f}")
    print(f"latency (whole detect call): {result_latency(summary['latency_ms'])}")
    if "inference_ms" in summary:
        print(f"latency (network only):      {result_latency(summary['inference_ms'])}")

    if args.out:
        write_report(
            Path(args.out),
            {
                "dataset": evalset.name,
                "manifest": str(args.manifest),
                "model": detector.config.model,
                "image_size": detector.config.image_size,
                "device": detector.device,
                "threshold": threshold,
                "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "environment": environment(),
                **summary,
            },
        )
        print(f"wrote {args.out}")
    return 0


def result_latency(stats: dict[str, float]) -> str:
    from rcfc.perception.evaluation import LatencyStats

    return str(LatencyStats(**stats))


def _cmd_servo_sim(args: argparse.Namespace) -> int:
    from dataclasses import replace
    from pathlib import Path

    from rcfc.config import Config, OperationalMode
    from rcfc.perception.servo import ServoGains
    from rcfc.safety.modes import policy_for
    from rcfc.sim.servo_sim import (
        Compensation,
        DetectorModel,
        EpisodeConfig,
        ServoEpisode,
        run_episode,
    )

    setup_logging(LoggingConfig(level="WARNING", directory=None))
    limits = [j.to_limit() for j in Config().robot.joints]
    scale = policy_for(OperationalMode(args.mode)).velocity_scale
    cfg = EpisodeConfig(
        duration_s=args.duration,
        seed=args.seed,
        compensation=Compensation(args.compensation),
        gains=ServoGains(gain=args.gain),
        detector=DetectorModel(latency_s=args.latency),
        velocity_scale=scale,
    )
    configs = [cfg]
    if args.compare:
        configs.append(replace(cfg, compensation=Compensation(args.compare)))
    plant_name = "mujoco" if args.view else args.plant
    print(
        f"SIMULATION ({plant_name} servo model, simulated detector): {args.duration:g} s, "
        f"seed {args.seed}, latency {args.latency:g} s, gain {args.gain:g}/s, "
        f"mode {args.mode} (velocity x{scale:g})"
    )

    if args.view:
        try:
            from rcfc.sim.servo_view import make_run, run_viewer
        except ImportError as exc:
            print(
                f"error: --view needs MuJoCo and OpenCV ({exc}); "
                "run: uv sync --extra sim --extra vision",
                file=sys.stderr,
            )
            return 2
        runs = [
            make_run(
                f"compensation: {c.compensation}",
                lambda plant, c=c: ServoEpisode(c, limits, plant),
            )
            for c in configs
        ]
        if not args.no_show:
            print("window: space pauses, q or Esc quits")
        run_viewer(
            runs,
            show=not args.no_show,
            save=Path(args.save) if args.save else None,
            speed=args.speed,
            scale=args.scale,
        )
        results = [(run.label, run.episode.result()) for run in runs]
        if args.save:
            print(f"saved {args.save}")
    else:
        results = []
        for c in configs:
            plant = None
            if args.plant == "mujoco":
                try:
                    from rcfc.sim.servo_sim import MuJoCoPlant
                except ImportError:
                    print("error: the MuJoCo plant needs: uv sync --extra sim", file=sys.stderr)
                    return 2
                plant = MuJoCoPlant()
            results.append((f"compensation: {c.compensation}", run_episode(c, limits, plant)))

    labels = {
        "in_view": "cat in view (fraction of time)",
        "centered": "cat within 64 px of centre",
        "rms_error_px": "RMS image error while in view (px)",
        "p95_error_px": "95th percentile image error (px)",
        "tracking": "controller had a target",
        "lost_events": "times the target was lost",
        "joint_travel_rad": "total joint travel (rad)",
        "peak_speed_rad_s": "peak joint speed (rad/s)",
        "velocity_clamps": "control steps with velocity clamped",
        "collision_refusals": "targets refused by the collision check",
    }
    for label, result in results:
        metrics = result.metrics()
        seconds = len(result.time_s) * result.config.control_dt
        print(f"{label} ({seconds:.1f} s simulated)")
        for key, text in labels.items():
            print(f"  {text:<40} {metrics[key]:.3f}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from rcfc.app.serve import ServeOptions, serve

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    setup_logging(config.logging)
    options = ServeOptions(
        camera=args.camera,
        backend=args.backend,
        host=args.host,
        port=args.port,
        webcam_index=args.webcam_index,
        web_dir=args.web_dir,
    )
    try:
        serve(config, options)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _add_detector_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", help="TOML config file ([perception] section)")
    p.add_argument("--model", help="weights path or official name, e.g. yolo26n.pt, yolo11s.pt")
    p.add_argument("--conf", type=float, help="confidence threshold (default from config)")
    p.add_argument("--device", help="auto | cpu | cuda:0")
    p.add_argument("--imgsz", type=int, help="network input size (multiple of 32)")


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

    detect = sub.add_parser(
        "detect", help="detect cats on a webcam (default 0), video file or images"
    )
    src = detect.add_mutually_exclusive_group()
    src.add_argument("--webcam", type=int, nargs="?", const=0, metavar="INDEX")
    src.add_argument("--video", help="video file")
    src.add_argument("--image", help="image file or folder of images")
    _add_detector_options(detect)
    detect.add_argument("--track", action="store_true", help="ByteTrack ids across frames")
    detect.add_argument("--save", help="write the annotated frames to this .mp4 file")
    detect.add_argument("--no-show", action="store_true", help="no window (headless)")
    detect.add_argument("--max-frames", type=int, help="stop after this many frames")
    detect.add_argument("--width", type=int, help="requested camera width in pixels")
    detect.add_argument("--height", type=int, help="requested camera height in pixels")
    detect.add_argument("-v", "--verbose", action="store_true", help="print every frame")
    detect.set_defaults(func=_cmd_detect)

    eval_detect = sub.add_parser(
        "eval-detect", help="precision/recall/AP/latency on an evaluation-set manifest"
    )
    eval_detect.add_argument(
        "manifest", help="manifest.json from tools/build_detection_eval_sets.py"
    )
    _add_detector_options(eval_detect)
    eval_detect.add_argument("--out", help="write the results as JSON here")
    eval_detect.set_defaults(func=_cmd_eval_detect)

    servo = sub.add_parser(
        "servo-sim", help="simulated visual servoing with injected detection latency"
    )
    servo.add_argument("--latency", type=float, default=0.1, help="detection latency (s)")
    servo.add_argument("--compensation", choices=["none", "ego", "predict"], default="predict")
    servo.add_argument("--gain", type=float, default=6.0, help="IBVS gain (1/s)")
    servo.add_argument("--duration", type=float, default=60.0)
    servo.add_argument("--seed", type=int, default=0, help="cat path and detector noise")
    servo.add_argument("--plant", choices=["kinematic", "mujoco"], default="kinematic")
    servo.add_argument(
        "--compare",
        choices=["none", "ego", "predict"],
        help="also run this compensation on the same cat and noise, side by side",
    )
    servo.add_argument(
        "--view", action="store_true", help="watch it: scene + wrist camera (MuJoCo, OpenCV)"
    )
    servo.add_argument("--save", help="with --view: write the frames to this .mp4 file")
    servo.add_argument("--no-show", action="store_true", help="with --view: no window")
    servo.add_argument("--speed", type=float, default=1.0, help="with --view: playback speed")
    servo.add_argument("--scale", type=float, default=0.75, help="with --view: window scale")
    servo.add_argument(
        "--mode",
        default="supervised_interaction",
        choices=["simulation", "hardware_test", "supervised_interaction", "unattended_monitoring"],
        help="operational mode (sets the velocity limit)",
    )
    servo.set_defaults(func=_cmd_servo_sim)

    serve = sub.add_parser("serve", help="run the phone app backend (API, live view, photos)")
    serve.add_argument("-c", "--config", help="TOML config file (default: $RCFC_CONFIG)")
    serve.add_argument(
        "--camera",
        default="sim",
        choices=["sim", "sim-lite", "webcam", "test"],
        help="sim: simulated wrist camera + cat (default); sim-lite: same, schematic, no "
        "OpenGL; webcam: real webcam + YOLO (detect extra); test: test pattern",
    )
    serve.add_argument("--webcam-index", type=int, default=0, help="with --camera webcam")
    serve.add_argument("--web-dir", help="built phone app to serve (default: web/dist)")
    serve.add_argument(
        "--backend",
        choices=["mock", "mujoco"],
        help="simulated arm backend (default: config, else mujoco if installed)",
    )
    serve.add_argument("--host", help="listen address (default: [app] host, 0.0.0.0)")
    serve.add_argument("--port", type=int, help="port (default: [app] port, 8000)")
    serve.set_defaults(func=_cmd_serve)

    check_env = sub.add_parser("check-env", help="report Python and optional dependencies")
    check_env.set_defaults(func=_cmd_check_env)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
