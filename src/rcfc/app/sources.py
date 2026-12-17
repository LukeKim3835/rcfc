"""App cameras: the simulated wrist camera (with a simulated cat) and a real webcam.

``SimWristCamera`` renders what the wrist camera on the arm would see, using the arm's
*current* joint positions (from the guarded arm, whatever the backend) and a cat
stand-in walking on the floor (``rcfc.sim.servo_sim.cat_path``, in wall-clock time).

* ``renderer="mujoco"``: MuJoCo offscreen render of the model's ``wrist_camera``, with the
  cat stand-in from ``rcfc.sim.servo_view`` (needs the ``sim`` extra and OpenGL).
* ``renderer="lite"``: a schematic drawing (floor grid + cat box) from the same camera
  model, numpy + OpenCV only. Used automatically if the MuJoCo renderer can't start.

Every frame carries the joint positions at capture and the cat's true pose (``truth``),
which only the *simulated* detector reads. Nothing here is real camera data.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from rcfc.app.camera import Camera
from rcfc.log import get_logger
from rcfc.perception.servo import WATCH_POSE, CameraIntrinsics, project
from rcfc.sim.servo_sim import CatMotionConfig, cat_corners, cat_path

log = get_logger(__name__)

# A calmer cat than the 3B experiment: mostly walking, long pauses, starts off to the
# side so Find My Cat has to search.
APP_CAT = CatMotionConfig(
    walk_speed=0.25,
    trot_speed=0.5,
    dash_speed=1.0,
    dash_probability=0.05,
    trot_probability=0.2,
    max_pause_s=6.0,
    start=(0.45, 0.85),
)
CAT_PATH_S = 600.0
CAT_PATH_DT = 0.05

JointsFn = Callable[[], Sequence[float] | None]


class SimulatedCat:
    """The cat stand-in's floor position at any wall-clock time (loops every 10 min)."""

    def __init__(self, seed: int = 0, motion: CatMotionConfig = APP_CAT) -> None:
        self.xy, self.heading = cat_path(CAT_PATH_S, CAT_PATH_DT, seed, motion)
        self.t0 = time.monotonic()

    def pose(self, t: float | None = None) -> tuple[np.ndarray, float]:
        elapsed = (time.monotonic() if t is None else t) - self.t0
        i = int((elapsed % CAT_PATH_S) / CAT_PATH_DT) % len(self.xy)
        return self.xy[i].copy(), float(self.heading[i])


class SimWristCamera(Camera):
    name = "sim-wrist"
    simulated = True
    on_arm = True

    def __init__(
        self,
        joints: JointsFn,
        *,
        renderer: str = "mujoco",
        cat: SimulatedCat | None = None,
        intrinsics: CameraIntrinsics | None = None,
        fps: float = 15.0,
        jpeg_quality: int = 80,
        meshes: bool | None = None,
    ) -> None:
        super().__init__(fps, jpeg_quality)
        if renderer not in ("mujoco", "lite"):
            raise ValueError("renderer must be 'mujoco' or 'lite'")
        self.renderer = renderer
        self.intrinsics = intrinsics or CameraIntrinsics()
        self.cat = cat or SimulatedCat()
        self._joints = joints
        self._meshes = meshes
        self._mj: dict[str, Any] | None = None  # created in the camera thread (GL context)

    def info(self) -> dict[str, Any]:
        return {**super().info(), "renderer": self.renderer}

    def _thread_exit(self) -> None:
        # The GL context belongs to the camera thread: release it there.
        if self._mj is not None:
            self._mj["renderer"].close()
            self._mj = None

    def _grab(self) -> tuple[np.ndarray, dict[str, Any]]:
        q = self._joints()
        q = tuple(float(v) for v in (q if q is not None else (*WATCH_POSE, 0.0)))
        t = time.monotonic()
        xy, heading = self.cat.pose(t)
        if self.renderer == "mujoco":
            try:
                image = self._render_mujoco(q, xy, heading)
            except Exception as exc:
                log.warning(
                    "MuJoCo rendering unavailable, using the schematic renderer",
                    extra={"data": {"error": str(exc)}},
                )
                self.renderer = "lite"
                image = render_lite(q, xy, heading, self.intrinsics)
        else:
            image = render_lite(q, xy, heading, self.intrinsics)
        truth = {"cat_xy": (float(xy[0]), float(xy[1])), "cat_heading": heading, "time": t}
        return image, {"joints_rad": q, "truth": truth}

    def _render_mujoco(self, q: Sequence[float], xy: np.ndarray, heading: float) -> np.ndarray:
        import mujoco

        if self._mj is None:
            from rcfc.sim.servo_view import view_model

            model = view_model(self._meshes)
            data = mujoco.MjData(model)
            intr = self.intrinsics
            self._mj = {
                "model": model,
                "data": data,
                "renderer": mujoco.Renderer(model, intr.height, intr.width),
                "qpos": [
                    model.joint(n).qposadr[0] for n in ("base", "shoulder", "elbow", "gripper")
                ],
                "cat": model.body("sim_cat").mocapid[0],
            }
        mj = self._mj
        model, data = mj["model"], mj["data"]
        for adr, value in zip(mj["qpos"], q, strict=False):
            data.qpos[adr] = value
        data.mocap_pos[mj["cat"]] = (float(xy[0]), float(xy[1]), 0.0)
        data.mocap_quat[mj["cat"]] = (math.cos(heading / 2), 0.0, 0.0, math.sin(heading / 2))
        mujoco.mj_forward(model, data)
        renderer = mj["renderer"]
        renderer.update_scene(data, "wrist_camera")
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render()[:, :, ::-1].copy()  # RGB -> BGR


def render_lite(
    q: Sequence[float], xy: Sequence[float], heading: float, intr: CameraIntrinsics
) -> np.ndarray:
    """Schematic wrist-camera view: sky, floor with a 0.25 m grid, the cat as a box.

    Per pixel: the viewing ray in world coordinates; where it points down it hits the
    floor (z = 0), and the hit point decides the grid shading."""
    import cv2

    from rcfc.robot.kinematics import forward_kinematics

    cam = forward_kinematics(q).camera
    rot, origin = cam[:3, :3], cam[:3, 3]
    u, v = np.meshgrid(np.arange(intr.width) + 0.5, np.arange(intr.height) + 0.5)
    rays = (
        np.stack(
            [(u - intr.cx) / intr.focal_px, (v - intr.cy) / intr.focal_px, np.ones_like(u)], axis=-1
        )
        @ rot.T
    )
    img = np.empty((intr.height, intr.width, 3), np.uint8)
    img[:] = (235, 225, 210)  # sky / wall (BGR)
    down = rays[..., 2] < -1e-6
    t = np.where(down, -origin[2] / np.where(down, rays[..., 2], -1.0), 1e3)
    fx = origin[0] + t * rays[..., 0]
    fy = origin[1] + t * rays[..., 1]
    cell = 0.25
    near_line = np.minimum(
        np.abs(fx / cell - np.round(fx / cell)), np.abs(fy / cell - np.round(fy / cell))
    )
    width = 0.02 + 0.01 * np.minimum(t, 10.0)  # lines stay visible in the distance
    floor = down & (t < 30.0)
    img[floor] = (150, 170, 185)
    img[floor & (near_line < width)] = (120, 135, 150)
    corners = cat_corners(xy, heading)
    pts = [project(q, c, intr) for c in corners]
    if all(p is not None for p in pts):
        uv = np.array([(p[0], p[1]) for p in pts if p is not None])
        hull = cv2.convexHull(np.clip(uv, -1e4, 1e4).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (60, 100, 140))
        cv2.polylines(img, [hull], True, (30, 50, 70), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        "SIMULATION (schematic)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    return img


class WebcamCamera(Camera):
    """A real webcam (OpenCV). Not on the arm: Find My Cat only watches and photographs."""

    simulated = False
    on_arm = False

    def __init__(
        self,
        index: int = 0,
        *,
        width: int | None = 640,
        height: int | None = 480,
        fps: float = 15.0,
        jpeg_quality: int = 80,
    ) -> None:
        super().__init__(fps, jpeg_quality)
        self.index = index
        self.name = f"webcam-{index}"
        self._size = (width, height)
        self._cap: Any = None

    def _open(self) -> None:
        import sys

        import cv2

        if sys.platform == "win32":
            self._cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)  # faster to open
        else:
            self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open webcam {self.index}")
        w, h = self._size
        if w:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        if h:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _grab(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        if self._cap is None:
            return None
        ok, image = self._cap.read()
        if not ok:
            raise RuntimeError("webcam returned no frame")
        return image, {}
