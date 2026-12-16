"""Render pictures of the RoArm-M2-S MuJoCo model for the docs.

    MUJOCO_GL=egl uv run --extra sim --with pillow python tools/render_model.py
    (on Windows: uv run --extra sim --with pillow python tools/render_model.py)

Writes docs/images/mujoco_roarm_m2s.png (three poses, scene camera),
docs/images/mujoco_wrist_camera.png (scene view and wrist-camera view side by side, with a
cat-sized stand-in on the floor) and docs/images/mujoco_look_at.png (the arm aimed at the
stand-in's head with rcfc.robot.kinematics.camera_look_at, which should centre it).
The stand-in exists only in this script, not in the model.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from rcfc.config import Config
from rcfc.robot import kinematics as kin

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src/rcfc/sim/models/roarm_m2s.xml"
OUT = ROOT / "docs/images"

POSES = {
    "init": (0.0, 0.0, 1.5708, 0.0),
    "reach": (1.2, 0.6, 1.9, 1.2),
    "look_up": (-1.2, -0.3, 0.9, 0.0),
}
CAMERA_POSE = (0.34, 0.0, 2.0, 0.0)  # leaning forward, camera looking down at the cat


def scene_with_cat() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(MODEL))
    cat = spec.worldbody.add_body(name="cat_stand_in", pos=[0.75, 0.26, 0.0], euler=[0, 0, 0.6])
    fur = [0.45, 0.45, 0.5, 1.0]
    common = {"contype": 0, "conaffinity": 0, "rgba": fur}
    cat.add_geom(
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.15, 0.07, 0.08], pos=[0, 0, 0.09], **common
    )
    cat.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.055], pos=[-0.16, 0, 0.17], **common)
    for side in (-1, 1):
        cat.add_geom(
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=[0.012, 0.02, 0.03],
            pos=[-0.17, side * 0.03, 0.225],
            **common,
        )
    cat.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.012, 0.09],
        pos=[0.2, 0, 0.12],
        euler=[0, 1.0, 0],
        **common,
    )
    return spec.compile()


def render(model: mujoco.MjModel, q: tuple[float, ...], camera: object, size: int) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[: len(q)] = q
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, size, size) as renderer:
        opt = mujoco.MjvOption()
        if not isinstance(camera, str):
            opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            opt.sitegroup[3] = 1
        renderer.update_scene(data, camera, opt)
        return renderer.render()


def scene_camera(lookat: tuple[float, float, float], distance: float, azimuth: float):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -18
    return cam


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    cam = scene_camera((0.08, 0.0, 0.3), 1.25, 145)
    poses = [render(model, q, cam, 400) for q in POSES.values()]
    Image.fromarray(np.concatenate(poses, axis=1)).save(OUT / "mujoco_roarm_m2s.png")

    scene = scene_with_cat()
    overview = render(scene, CAMERA_POSE, scene_camera((0.35, 0.12, 0.2), 1.4, 160), 480)
    wrist = render(scene, CAMERA_POSE, "wrist_camera", 480)
    Image.fromarray(np.concatenate([overview, wrist], axis=1)).save(OUT / "mujoco_wrist_camera.png")
    limits = [j.to_limit() for j in Config().robot.joints]
    head = scene.body("cat_stand_in")
    data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, data)
    head_world = data.geom_xpos[head.geomadr[0] + 1]  # second geom of the stand-in = head
    look = kin.camera_look_at(head_world, 0.35, (0.0, 0.0, 1.5708), limits)
    q = (*look.q, 0.0)
    overview = render(scene, q, scene_camera((0.35, 0.12, 0.2), 1.4, 160), 480)
    wrist = render(scene, q, "wrist_camera", 480)
    centre = wrist.shape[0] // 2
    wrist = wrist.copy()
    wrist[centre - 1 : centre + 2, centre - 15 : centre + 16] = (255, 40, 40)
    wrist[centre - 15 : centre + 16, centre - 1 : centre + 2] = (255, 40, 40)
    Image.fromarray(np.concatenate([overview, wrist], axis=1)).save(OUT / "mujoco_look_at.png")
    angles = ", ".join(f"{v:+.3f}" for v in look.q)
    print(f"look-at: q=({angles}) rad, error {look.error_m * 1000:.3f} mm")
    print(f"wrote images to {OUT}")


if __name__ == "__main__":
    main()
