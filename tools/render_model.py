"""Render pictures of the RoArm-M2-S MuJoCo model for the docs.

    uv run rcfc fetch-meshes        # once; without the meshes the arm is drawn as boxes
    MUJOCO_GL=egl uv run --extra sim --with pillow python tools/render_model.py
    (on Windows: uv run --extra sim --with pillow python tools/render_model.py)

Writes docs/images/mujoco_roarm_m2s.png (three poses, scene camera),
docs/images/mujoco_wrist_camera.png (scene view and wrist-camera view side by side, with a
cat-sized stand-in on the floor) and docs/images/mujoco_look_at.png (the arm aimed at the
stand-in's head with rcfc.robot.kinematics.camera_look_at, which should centre it).
docs/images/wrist_camera_riser.png compares camera riser heights (wrist view at the
look-down pose) and prints how much of each image the arm itself covers.
The stand-in exists only in this script, not in the model.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from rcfc.config import Config
from rcfc.robot import collision
from rcfc.robot import kinematics as kin
from rcfc.sim.model import build_spec, load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
# Top face of the forearm under the camera, link3 frame (official mesh: x >= -0.0155; the
# forearm's top side faces -x). The camera centre sits RISER_M above it.
FOREARM_TOP_X = -0.0155
RISER_HEIGHTS_M = (0.02, 0.04, 0.06)

POSES = {
    "init": (0.0, 0.0, 1.5708, 0.0),
    "reach": (1.2, 0.6, 1.9, 1.2),
    "look_up": (-1.2, -0.3, 0.9, 0.0),
}
CAMERA_POSE = (0.34, 0.0, 2.0, 0.0)  # leaning forward, camera looking down at the cat


def set_riser(spec: mujoco.MjSpec, height_m: float) -> None:
    """Put the camera centre height_m above the forearm top, the riser filling the gap."""
    housing = spec.geom("wrist_camera_housing")
    half = housing.size[0]
    spec.body("wrist_camera_mount").pos[0] = FOREARM_TOP_X - height_m
    riser = spec.geom("wrist_camera_riser")
    riser.size[0] = max((height_m - half) / 2, 0.001)
    riser.pos[0] = half + riser.size[0]


def scene_with_cat(riser_m: float | None = None) -> mujoco.MjModel:
    spec = build_spec()
    if riser_m is not None:
        set_riser(spec, riser_m)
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


def capsule_scene() -> mujoco.MjModel:
    """The arm with the collision checker's capsules drawn translucent over it."""
    spec = build_spec()
    bodies = {
        "base": "base_link",
        "link1": "link1",
        "link2": "link2",
        "link3": "link3",
        "gripper": "gripper_link",
    }
    for capsule in collision.ALL_CAPSULES:
        spec.body(bodies[capsule.frame]).add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*capsule.a, *capsule.b],
            size=[capsule.radius, 0, 0],
            contype=0,
            conaffinity=0,
            rgba=[0.2, 0.55, 1.0, 0.35],
        )
    return spec.compile()


def render(
    model: mujoco.MjModel, q: tuple[float, ...], camera: object, size: int, frames: bool = False
) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[: len(q)] = q
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, size, size) as renderer:
        opt = mujoco.MjvOption()
        if frames:
            opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            opt.sitegroup[3] = 1
        renderer.update_scene(data, camera, opt)
        # Software (EGL/OSMesa) shadow maps speckle the floor; the pictures read better without.
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render()


def arm_pixels(model: mujoco.MjModel, q: tuple[float, ...], size: int) -> float:
    """Fraction of the wrist-camera image covered by the arm's own geoms."""
    data = mujoco.MjData(model)
    data.qpos[: len(q)] = q
    mujoco.mj_forward(model, data)
    arm_bodies = {model.body(n).id for n in ("link3", "gripper_link", "wrist_camera_mount")}
    with mujoco.Renderer(model, size, size) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, "wrist_camera")
        segmentation = renderer.render()
    ids, types = segmentation[..., 0], segmentation[..., 1]
    geom = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    arm = np.zeros_like(geom)
    arm[geom] = np.isin(model.geom_bodyid[ids[geom]], list(arm_bodies))
    return float(arm.mean())


def scene_camera(lookat: tuple[float, float, float], distance: float, azimuth: float):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -18
    return cam


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    print("model:", "official meshes" if model.nmesh else "bounding boxes (no meshes fetched)")
    cam = scene_camera((0.08, 0.0, 0.28), 0.95, 145)
    poses = [render(model, q, cam, 400) for q in POSES.values()]
    Image.fromarray(np.concatenate(poses, axis=1)).save(OUT / "mujoco_roarm_m2s.png")
    capsules = capsule_scene()
    views = [
        render(capsules, POSES["reach"], scene_camera((0.1, 0.12, 0.2), 0.75, 145), 480),
        render(capsules, (0.0, 0.0, 2.95, 0.6), scene_camera((0.03, 0.0, 0.25), 0.6, 100), 480),
    ]
    Image.fromarray(np.concatenate(views, axis=1)).save(OUT / "collision_capsules.png")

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

    views = []
    for riser in RISER_HEIGHTS_M:
        scene = scene_with_cat(riser)
        views.append(render(scene, CAMERA_POSE, "wrist_camera", 360))
        for gripper in (0.0, 1.2):
            covered = arm_pixels(scene, (*CAMERA_POSE[:3], gripper), 360)
            print(
                f"riser {riser * 100:.0f} cm, gripper {gripper:.1f} rad: arm covers "
                f"{covered * 100:.0f}% of the wrist image"
            )
    Image.fromarray(np.concatenate(views, axis=1)).save(OUT / "wrist_camera_riser.png")
    print(f"wrote images to {OUT}")


if __name__ == "__main__":
    main()
