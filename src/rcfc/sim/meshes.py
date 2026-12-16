"""Official RoArm-M2-S STL meshes: where they come from, where they live, how to fetch them.

The meshes are part of Waveshare's ``roarm_ws`` ROS 2 package. That repository has no
license file, so RCFC does not redistribute them: ``rcfc fetch-meshes`` (or
``tools/fetch_meshes.py``) downloads them from GitHub at a pinned commit and checks each
file's SHA-256, and the MuJoCo model uses them when they are present (``rcfc.sim.model``).
Without them, the model falls back to the bounding boxes in ``models/roarm_m2s.xml``.

Fetching needs only the standard library; the geometry helpers at the end use NumPy (a core
dependency), so none of this needs the ``sim`` extra.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROARM_WS_COMMIT = "40dbd84b553695212fab713e8465f817ba95454d"
MESH_URL = (
    "https://raw.githubusercontent.com/waveshareteam/roarm_ws/"
    f"{ROARM_WS_COMMIT}/src/roarm_main/roarm_description/meshes/roarm_m2/{{name}}"
)
# File name -> SHA-256 of the file at ROARM_WS_COMMIT. Binary STL, units of metres, each in
# the frame of the URDF link of the same name.
MESH_SHA256 = {
    "base_link.stl": "76cefc1f081f99657ecded3df3df213a822702ec83ce947473e590b10b62dce3",
    "link1.stl": "1068685550867a7d7b896b520397cbce9dfd387bcdabe40d83d4173870be5118",
    "link2.stl": "c03138ec0baf08bd8cfb758acaba224c36f7b6ca6198c6bff0149eb94dd376be",
    "link3.stl": "2d43a8d82b1403e5c015886f131ac4b71966a9d2fe627977a4c7cf290b5a4dc4",
    "gripper_link.stl": "09ed814c2b79b43f73a7a886474c0b0c520aabf6b6e474f979663a5fd6d9947a",
}
MESH_DIR_ENV = "RCFC_MESH_DIR"
# src/rcfc/sim/meshes.py -> repository root /data/meshes/roarm_m2 (data/ is git-ignored).
_DEFAULT_MESH_DIR = Path(__file__).resolve().parents[3] / "data" / "meshes" / "roarm_m2"


def default_mesh_dir() -> Path:
    """``$RCFC_MESH_DIR`` if set, else ``data/meshes/roarm_m2`` in the repository."""
    env = os.environ.get(MESH_DIR_ENV)
    return Path(env) if env else _DEFAULT_MESH_DIR


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def missing_or_modified(mesh_dir: Path | None = None) -> list[str]:
    """Mesh files that are absent from ``mesh_dir`` or differ from the pinned version."""
    mesh_dir = mesh_dir or default_mesh_dir()
    return [
        name
        for name, digest in MESH_SHA256.items()
        if not (mesh_dir / name).is_file() or _sha256(mesh_dir / name) != digest
    ]


def meshes_available(mesh_dir: Path | None = None) -> bool:
    return not missing_or_modified(mesh_dir)


def fetch_meshes(mesh_dir: Path | None = None, *, timeout_s: float = 30.0) -> list[Path]:
    """Download the pinned meshes into ``mesh_dir``; verified files are not downloaded again.

    A file whose checksum does not match is never written, so a half-finished or altered
    download cannot be mistaken for the real mesh."""
    mesh_dir = mesh_dir or default_mesh_dir()
    mesh_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in missing_or_modified(mesh_dir):
        url = MESH_URL.format(name=name)
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            content = response.read()
        digest = hashlib.sha256(content).hexdigest()
        if digest != MESH_SHA256[name]:
            raise RuntimeError(f"{name}: SHA-256 {digest} does not match the pinned file")
        path = mesh_dir / name
        path.write_bytes(content)
        written.append(path)
    return written


# -- geometry ---------------------------------------------------------------------------


def read_stl(path: Path) -> np.ndarray:
    """Triangles of a binary STL file as an (n, 3, 3) array: triangle, corner, xyz."""
    content = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", content, 80)
    if len(content) != 84 + 50 * count:
        raise ValueError(f"{path}: not a binary STL with {count} triangles")
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])
    triangles = np.frombuffer(content, dtype=record, count=count, offset=84)["corners"]
    return triangles.astype(float)


def clip_to_box(triangles: np.ndarray, bounds: Sequence[tuple[int, float, float]]) -> np.ndarray:
    """Corner points of the parts of ``triangles`` inside an axis-aligned box.

    ``bounds`` lists ``(axis, lower, upper)`` constraints (use +-inf for an open side); an
    empty list keeps everything. Each triangle is clipped against every bounding plane in
    turn (Sutherland-Hodgman). The convex hull of the returned points contains exactly the
    part of the surface inside the box, so boxes that tile space split a mesh into pieces
    whose hulls together cover it."""
    planes = [
        (axis, bound, keep_below)
        for axis, lower, upper in bounds
        for bound, keep_below in ((upper, True), (lower, False))
        if math.isfinite(bound)
    ]
    points: list[np.ndarray] = []
    for triangle in triangles:
        polygon = list(triangle)
        for axis, bound, keep_below in planes:
            clipped = []
            for i, p in enumerate(polygon):
                q = polygon[(i + 1) % len(polygon)]
                p_in = p[axis] <= bound if keep_below else p[axis] >= bound
                q_in = q[axis] <= bound if keep_below else q[axis] >= bound
                if p_in:
                    clipped.append(p)
                if p_in != q_in:
                    clipped.append(p + (bound - p[axis]) / (q[axis] - p[axis]) * (q - p))
            polygon = clipped
            if not polygon:
                break
        points.extend(polygon)
    if not points:
        return np.zeros((0, 3))
    return np.unique(np.array(points), axis=0)
