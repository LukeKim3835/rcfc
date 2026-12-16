"""Build the MuJoCo model of the RoArm-M2-S, with the official meshes when available.

``models/roarm_m2s.xml`` is self-contained: every link is drawn and collides as the
bounding box of its official STL mesh. When the meshes have been fetched
(``rcfc fetch-meshes``, see ``rcfc.sim.meshes``), :func:`load_model` replaces the boxes:

* ``<body>_mesh``: the whole mesh, for drawing only (no contacts).
* ``<piece>_hull``: one collision geom per piece of the mesh, the same pieces that the
  collision checker covers with capsules (``rcfc.robot.collision.CAPSULES``). MuJoCo
  collides a mesh as its convex hull; a hull per piece follows a long, bent part much more
  closely than one hull of the whole link (a small convex decomposition).

The boxes stay in the model but no longer collide, in the hidden geom group 3.
Kinematics, masses and inertias come from the URDF in both variants and are identical.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from rcfc.robot.collision import CAPSULES
from rcfc.sim import MODEL_PATH
from rcfc.sim.meshes import clip_to_box, default_mesh_dir, missing_or_modified, read_stl

__all__ = ["MODEL_PATH", "build_spec", "load_model", "uses_meshes"]

# Body -> (STL file, bounding-box geom it replaces, colour).
LINK_MESHES = {
    "base_link": ("base_link.stl", "base_box", (0.2, 0.2, 0.22, 1.0)),
    "link1": ("link1.stl", "link1_box", (0.75, 0.75, 0.78, 1.0)),
    "link2": ("link2.stl", "link2_box", (0.75, 0.75, 0.78, 1.0)),
    "link3": ("link3.stl", "link3_box", (0.75, 0.75, 0.78, 1.0)),
    "gripper_link": ("gripper_link.stl", "gripper_box", (0.9, 0.55, 0.2, 1.0)),
}
# Kinematics frame name (rcfc.robot.kinematics) -> MJCF body.
FRAME_BODIES = {
    "base": "base_link",
    "link1": "link1",
    "link2": "link2",
    "link3": "link3",
    "gripper": "gripper_link",
}
HIDDEN_GROUP = 3


def build_spec(*, meshes: bool | None = None, mesh_dir: Path | None = None) -> mujoco.MjSpec:
    """The model as an editable ``MjSpec``.

    ``meshes``: True requires the meshes (error if absent or modified), False never uses
    them, None (default) uses them when they are present and verified."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    mesh_dir = mesh_dir or default_mesh_dir()
    if meshes is False:
        return spec
    missing = missing_or_modified(mesh_dir)
    if missing:
        if meshes:
            raise FileNotFoundError(
                f"meshes missing or modified in {mesh_dir}: {', '.join(missing)}; "
                "run `uv run rcfc fetch-meshes`"
            )
        return spec
    boxes = {}
    for body_name, (file_name, box_name, rgba) in LINK_MESHES.items():
        mesh_name = body_name + "_mesh"
        spec.add_mesh(name=mesh_name, file=str(mesh_dir / file_name))
        box = spec.geom(box_name)
        boxes[file_name] = (box.contype, box.conaffinity)
        spec.body(body_name).add_geom(
            name=mesh_name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            contype=0,
            conaffinity=0,
            rgba=rgba,
        )
        box.contype = box.conaffinity = 0
        box.group = HIDDEN_GROUP
    for capsule in CAPSULES:
        if capsule.mesh is None:
            continue
        triangles = read_stl(mesh_dir / capsule.mesh)
        points = clip_to_box(triangles, capsule.piece)
        hull_name = capsule.name + "_hull"
        spec.add_mesh(name=hull_name, uservert=points.ravel().tolist())
        contype, conaffinity = boxes[capsule.mesh]
        spec.body(FRAME_BODIES[capsule.frame]).add_geom(
            name=hull_name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=hull_name,
            contype=contype,
            conaffinity=conaffinity,
            group=HIDDEN_GROUP,
        )
    return spec


def uses_meshes(model: mujoco.MjModel) -> bool:
    return model.nmesh > 0


def load_model(*, meshes: bool | None = None, mesh_dir: Path | None = None) -> mujoco.MjModel:
    """Compile the arm model; see :func:`build_spec` for ``meshes``."""
    return build_spec(meshes=meshes, mesh_dir=mesh_dir).compile()
