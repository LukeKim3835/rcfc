"""Watch the visual-servoing simulation: ``rcfc servo-sim --view``.

One window, one row per run (e.g. compensation on and off, same cat, same noise):

* left: the scene from behind the robot (MuJoCo render): the arm, the cat stand-in
  walking on the floor, and a red disc where the controller believes the cat is;
* right: the wrist camera (MuJoCo render of the model's ``wrist_camera``) with
  overlays: the newest accepted detection (green box, drawn where it was seen, i.e.
  late by the latency), the point the controller steers on (yellow cross), the true
  cat centre now (red dot) and the 64 px centre zone (white circle).

The cat stand-in and the disc exist only in this viewer's copy of the model (no
collisions). Everything shown is simulation with an assumed detector.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from rcfc.sim.model import build_spec
from rcfc.sim.servo_sim import (
    CAT_HEIGHT,
    CAT_LENGTH,
    CAT_WIDTH,
    MuJoCoPlant,
    ServoEpisode,
    StepState,
)

FUR = [0.55, 0.45, 0.38, 1.0]
WIDTH, HEIGHT = 640, 480


def view_model(meshes: bool | None = None) -> mujoco.MjModel:
    """The arm model plus a mocap cat stand-in and an estimate marker, larger floor."""
    spec = build_spec(meshes=meshes)
    floor = spec.geom("floor")
    floor.size[0] = floor.size[1] = 2.0
    common = {"contype": 0, "conaffinity": 0}
    cat = spec.worldbody.add_body(name="sim_cat", mocap=True, pos=[1, 0, 0])
    body_r = [CAT_LENGTH * 0.38, CAT_WIDTH * 0.5, CAT_HEIGHT * 0.32]
    cat.add_geom(
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        size=body_r,
        pos=[-0.03, 0, CAT_HEIGHT * 0.45],
        rgba=FUR,
        **common,
    )
    cat.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.065, 0, 0],
        pos=[CAT_LENGTH * 0.36, 0, CAT_HEIGHT * 0.78],
        rgba=FUR,
        **common,
    )
    for side in (-1, 1):
        cat.add_geom(
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=[0.012, 0.022, 0.035],
            pos=[CAT_LENGTH * 0.36, side * 0.035, CAT_HEIGHT * 0.78 + 0.07],
            rgba=FUR,
            **common,
        )
        for end in (-1, 1):
            cat.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[0.02, CAT_HEIGHT * 0.2, 0],
                pos=[end * CAT_LENGTH * 0.25, side * 0.06, CAT_HEIGHT * 0.2],
                rgba=FUR,
                **common,
            )
    cat.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.015, 0.11, 0],
        pos=[-CAT_LENGTH * 0.5, 0, CAT_HEIGHT * 0.55],
        euler=[0, 1.0, 0],
        rgba=FUR,
        **common,
    )
    marker = spec.worldbody.add_body(name="sim_estimate", mocap=True, pos=[0, 0, -1])
    marker.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.09, 0.003, 0],
        rgba=[0.9, 0.15, 0.1, 0.55],
        **common,
    )
    return spec.compile()


@dataclass
class ViewRun:
    label: str
    episode: ServoEpisode
    plant: MuJoCoPlant
    renderer: mujoco.Renderer
    last: StepState | None = None


def make_run(label: str, episode_factory, meshes: bool | None = None) -> ViewRun:  # type: ignore[no-untyped-def]
    model = view_model(meshes)
    plant = MuJoCoPlant(model=model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    return ViewRun(label, episode_factory(plant), plant, renderer)


def _scene_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.6, 0.0, 0.05)
    cam.distance, cam.azimuth, cam.elevation = 2.2, 0.0, -35.0  # from behind the robot
    return cam


def _place_mocap(run: ViewRun, state: StepState) -> None:
    model, data = run.plant.model, run.plant.data
    cat = model.body("sim_cat").mocapid[0]
    data.mocap_pos[cat] = (*state.cat_xy, 0.0)
    h = state.cat_heading
    data.mocap_quat[cat] = (math.cos(h / 2), 0.0, 0.0, math.sin(h / 2))
    est = model.body("sim_estimate").mocapid[0]
    if state.estimate_world is not None:
        data.mocap_pos[est] = (state.estimate_world[0], state.estimate_world[1], 0.004)
    else:
        data.mocap_pos[est] = (0.0, 0.0, -1.0)
    mujoco.mj_kinematics(model, data)


def _render(run: ViewRun, camera: object) -> np.ndarray:
    run.renderer.update_scene(run.plant.data, camera)
    run.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    return run.renderer.render()[:, :, ::-1].copy()  # RGB -> BGR for OpenCV


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55) -> None:
    import cv2

    # Outline by offset copies: a thicker stroke would also widen the glyph spacing.
    x, y = org
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
        cv2.putText(
            img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA
        )
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _shade(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Darken a box so white text on the light floor stays readable."""
    img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * 0.45).astype(img.dtype)


def annotate_wrist(img: np.ndarray, run: ViewRun, state: StepState) -> np.ndarray:
    import cv2

    intr = run.episode.intr
    c = (round(intr.cx), round(intr.cy))
    radius = round(run.episode.cfg.centered_radius_px)
    cv2.circle(img, c, radius, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    det = state.detection
    if det is not None:
        cv2.rectangle(
            img, (round(det.x1), round(det.y1)), (round(det.x2), round(det.y2)), (60, 200, 60), 2
        )
        age = (state.detection_age_s or 0.0) * 1000
        _text(img, f"detection {age:.0f} ms old", (round(det.x1), max(round(det.y1) - 6, 14)), 0.45)
    if state.feature_px is not None:
        f = (round(state.feature_px[0]), round(state.feature_px[1]))
        cv2.drawMarker(img, f, (0, 230, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
    if state.true_px is not None and intr.contains(*state.true_px):
        cv2.circle(img, (round(state.true_px[0]), round(state.true_px[1])), 6, (40, 40, 230), -1)
    legend = [
        ((60, 200, 60), "detection (late)"),
        ((0, 230, 255), "controller target"),
        ((40, 40, 230), "true cat centre"),
    ]
    _shade(img, 4, HEIGHT - 12 - 20 * len(legend), 200, HEIGHT - 4)
    for i, (color, text) in enumerate(legend):
        y = HEIGHT - 12 - 20 * (len(legend) - 1 - i)
        cv2.rectangle(img, (10, y - 10), (22, y + 2), color, -1)
        _text(img, text, (28, y), 0.45)
    return img


def annotate_scene(img: np.ndarray, run: ViewRun, state: StepState) -> np.ndarray:
    m = run.episode.result().metrics() if run.episode.k > 1 else None
    cfg = run.episode.cfg
    _text(img, run.label, (10, 24), 0.65)
    _text(
        img,
        f"t={state.time_s:5.1f}s  latency {cfg.detector.latency_s * 1000:.0f} ms  "
        f"gain {cfg.gains.gain:g}/s",
        (10, 48),
    )
    if m is not None:
        _text(
            img,
            f"centred so far: {m['centered'] * 100:.0f} %   lost: {m['lost_events']:.0f}",
            (10, 72),
        )
    _text(img, "SIMULATION", (WIDTH - 130, 24), 0.55)
    _shade(img, 4, HEIGHT - 28, 330, HEIGHT - 4)
    _text(img, "red disc = estimated cat position", (10, HEIGHT - 12), 0.45)
    return img


def run_viewer(
    runs: Sequence[ViewRun],
    *,
    show: bool = True,
    save: Path | None = None,
    speed: float = 1.0,
    scale: float = 0.75,
    fps: float = 25.0,
) -> None:
    """Step every run in lockstep, render about ``fps`` frames per simulated second."""
    import cv2

    episode = runs[0].episode
    every = max(1, round(1.0 / (fps * episode.dt)))
    writer = None
    start = time.perf_counter()
    paused = False
    frame = None
    while not episode.done:
        if not paused:
            for _ in range(every):
                if episode.done:
                    break
                for run in runs:
                    run.last = run.episode.step()
            rows = []
            for run in runs:
                assert run.last is not None
                _place_mocap(run, run.last)
                scene = annotate_scene(_render(run, _scene_camera()), run, run.last)
                wrist = annotate_wrist(_render(run, "wrist_camera"), run, run.last)
                rows.append(np.hstack([scene, wrist]))
            frame = np.vstack(rows)
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if save is not None:
                if writer is None:
                    save.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                    )
                writer.write(frame)
        if show and frame is not None:
            cv2.imshow("rcfc servo-sim (SIMULATION)", frame)
            # Real-time pacing: wait until wall time catches up with simulated time.
            sim_t = runs[0].last.time_s if runs[0].last else 0.0
            ahead_ms = (sim_t / speed - (time.perf_counter() - start)) * 1000
            key = cv2.waitKey(max(1, int(ahead_ms))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                start = time.perf_counter() - sim_t / speed
    if writer is not None:
        writer.release()
    if show and frame is not None:
        _text(frame, "finished - press any key", (10, frame.shape[0] - 40), 0.7)
        cv2.imshow("rcfc servo-sim (SIMULATION)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    for run in runs:
        run.renderer.close()
