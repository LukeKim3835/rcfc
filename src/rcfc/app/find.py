"""Find My Cat: search, aim the wrist camera at the cat, take a photo.

A "look, then move" loop. Every motion is an ordinary guarded ``move_joints`` through
``Runtime.move_to`` (mode speed limit, joint limits, collision check), and Stop cancels
it at once. No joint targets are streamed: continuous visual servoing on the real arm
waits for the streaming-command design (PERCEPTION.md, 3B), so this loop works without
it.

1. Ready pose (forearm level, camera 15 deg down).
2. **Search:** watch for ``dwell_s``; if no cat is confirmed (3 consecutive frames, the
   3B ``TargetSelector``), turn the base to the next scan angle (``SCAN_BASE_RAD``: a
   sweep to one side in 0.6 rad steps, then the other; the camera sees about 1.3 rad
   horizontally) and watch again.
3. **Aim:** turn the detection's centre pixel into a floor point (back-projection with
   the joint angles *at capture time*, cat centre assumed ``cat_height_m`` above the
   floor), then solve ``camera_look_at`` for that point at the current distance and move
   there. If IK fails or the guard refuses the pose, turn the base only.
4. **Photo:** once the cat's centre is within ``centered_px`` of the image centre, save
   that frame. Give up after ``timeout_s`` (the MVP criterion is 30 s).

With a camera that is not on the arm (a webcam), steps 1-3 are skipped: Find waits for a
confirmed cat and photographs it.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rcfc.app.camera import CameraFrame
from rcfc.app.detection import FrameDetector
from rcfc.app.runtime import Job, Runtime
from rcfc.log import get_logger
from rcfc.perception.servo import WATCH_POSE, CameraIntrinsics, back_project
from rcfc.perception.targeting import TargetSelector
from rcfc.perception.types import Detection
from rcfc.robot.errors import CommandRejectedError
from rcfc.robot.kinematics import camera_look_at, forward_kinematics

log = get_logger(__name__)

# Sweep left, then right; 0.6 rad steps (the camera sees ~1.3 rad, so views overlap by
# half and a cat near the edge of one view is in the middle of the next).
SCAN_BASE_RAD = (0.0, 0.6, 1.2, 1.8, 2.4, 3.0, -0.6, -1.2, -1.8, -2.4, -3.0)


@dataclass(frozen=True)
class FindConfig:
    timeout_s: float = 30.0
    dwell_s: float = 0.8  # watch this long at each scan pose
    centered_px: float = 64.0  # same "centred" radius as the 3B experiment
    max_aim_steps: int = 8
    cat_height_m: float = 0.12  # assumed height of a cat's body centre (sim box: 0.125)
    min_distance_m: float = 0.3
    max_distance_m: float = 1.5


@dataclass
class _Seen:
    detection: Detection
    frame: CameraFrame


class FindMyCat:
    def __init__(
        self,
        runtime: Runtime,
        detector: FrameDetector,
        intrinsics: CameraIntrinsics | None = None,
        config: FindConfig | None = None,
    ) -> None:
        self.rt = runtime
        self.detector = detector
        self.intr = intrinsics or CameraIntrinsics()
        self.cfg = config or FindConfig()

    def start(self) -> Job:
        return self.rt.start_job("find", self.run)

    # -- the job ---------------------------------------------------------------------------

    def run(self, job: Job) -> dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + self.cfg.timeout_s
        on_arm = self.rt.camera.on_arm
        selector = TargetSelector()
        scan = 0
        aim_steps = 0
        if on_arm:
            self._progress(job, "moving to the ready pose")
            self.rt.move_to(self.rt.ready_pose_target(), job)
        self._progress(job, "searching")
        while time.monotonic() < deadline:
            seen = self._watch(job, selector, min(self.cfg.dwell_s, deadline - time.monotonic()))
            if seen is None:
                if on_arm:
                    scan = (scan + 1) % len(SCAN_BASE_RAD)
                    self._progress(job, f"searching (scan {scan + 1}/{len(SCAN_BASE_RAD)})")
                    self._move(job, self._scan_pose(scan))
                    selector.reset()
                continue
            error = self._error_px(seen.detection)
            if not on_arm or error <= self.cfg.centered_px:
                photo = self.rt.capture("find", seen.detection, frame=seen.frame)
                elapsed = time.monotonic() - t0
                self._progress(job, "found")
                return {
                    "found": True,
                    "photo_id": photo.id,
                    "time_s": round(elapsed, 2),
                    "error_px": round(error, 1),
                    "aim_steps": aim_steps,
                    "confidence": round(seen.detection.confidence, 3),
                    "detector": self.detector.name,
                }
            if aim_steps >= self.cfg.max_aim_steps:
                break
            aim_steps += 1
            self._progress(job, f"aiming (step {aim_steps}, {error:.0f} px off centre)")
            self._aim(job, seen)
            selector.reset()  # the image moved: start a fresh confirmation
        self._progress(job, "not found")
        return {
            "found": False,
            "time_s": round(time.monotonic() - t0, 2),
            "aim_steps": aim_steps,
            "detector": self.detector.name,
        }

    # -- steps -----------------------------------------------------------------------------

    def _watch(self, job: Job, selector: TargetSelector, dwell_s: float) -> _Seen | None:
        """Detect on new frames for ``dwell_s``; return the first confirmed target."""
        end = time.monotonic() + max(dwell_s, 0.0)
        last_index = -1
        while time.monotonic() < end:
            if job.cancel.is_set():
                from rcfc.app.runtime import Cancelled

                raise Cancelled
            frame = self.rt.camera.wait_newer(last_index, timeout_s=0.5)
            if frame is None:
                continue
            last_index = frame.index
            dets = self.detector.detect(frame)
            target = selector.update(dets, frame.timestamp_s)
            self.rt.set_overlay(dets, target)
            if target is not None:
                return _Seen(target, frame)
        return None

    def _aim(self, job: Job, seen: _Seen) -> None:
        q = seen.frame.joints_rad
        current = self.rt.joint_positions()
        if q is None or current is None:
            raise RuntimeError("camera frames carry no joint positions")
        target = self._look_at_target(q, seen.detection)
        if target is not None:
            try:
                self.rt.move_to((*target, *current[3:]), job)
                return
            except CommandRejectedError as exc:
                log.info(
                    "look-at pose refused, turning the base only",
                    extra={"data": {"reasons": exc.reasons}},
                )
        # Fallback: turn the base towards the cat (camera x to the right = negative yaw).
        u = seen.detection.center[0]
        turn = -math.atan2(u - self.intr.cx, self.intr.focal_px)
        self._move(job, (current[0] + turn, *current[1:]))

    def _look_at_target(self, q: tuple[float, ...], det: Detection) -> tuple[float, ...] | None:
        world = back_project(q[:3], det.center, self.intr, plane_z=self.cfg.cat_height_m)
        if world is None:
            return None
        cam = forward_kinematics(q[:3]).camera[:3, 3]
        distance = float(
            np.clip(np.linalg.norm(world - cam), self.cfg.min_distance_m, self.cfg.max_distance_m)
        )
        limits = self.rt.arm.capabilities.joints[:3]
        result = camera_look_at(world, distance, q[:3], limits)
        return result.q if result.converged else None

    def _scan_pose(self, i: int) -> tuple[float, ...]:
        current = self.rt.joint_positions() or (0.0,) * 4
        base_limit = self.rt.arm.capabilities.joints[0]
        base = float(np.clip(SCAN_BASE_RAD[i], base_limit.lower_rad, base_limit.upper_rad))
        return (base, *WATCH_POSE[1:3], *current[3:])

    def _move(self, job: Job, target: tuple[float, ...]) -> None:
        limits = self.rt.arm.capabilities.joints
        clipped = tuple(
            float(np.clip(v, lim.lower_rad + 0.01, lim.upper_rad - 0.01))
            for v, lim in zip(target, limits, strict=True)
        )
        self.rt.move_to(clipped, job)

    def _error_px(self, det: Detection) -> float:
        u, v = det.center
        return math.hypot(u - self.intr.cx, v - self.intr.cy)

    def _progress(self, job: Job, message: str) -> None:
        job.message = message
        self.rt.events.publish({"type": "job", "job": job.to_json()})
