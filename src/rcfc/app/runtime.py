"""The app's runtime: the guarded arm, the camera, the photo store and one job at a time.

Threads
-------
* **monitor** (50 Hz): reads the arm status (this also advances the MuJoCo simulation to
  the wall clock), caches it for the API, and measures stop latency.
* **job**: at most one long-running command (ready pose, Find My Cat). It moves the arm
  only through ``move_to``.
* the camera's own thread (``rcfc.app.camera``).
* HTTP and WebSocket handlers call in from Uvicorn's threads/event loop.

Safety
------
* The arm is the ``SafetyGuard`` from ``create_robot``: every motion is validated (mode
  policy, joint limits, velocity, collisions) before it reaches the backend.
* Every arm call happens under one lock, held only for the call itself (never while
  waiting for a motion), so ``stop`` gets the arm within one backend call.
* ``stop`` first cancels the job, then stops the arm. ``move_to`` checks the job's cancel
  flag *inside* the lock, right before commanding, so a motion can't start after a
  stop: either it started before (and ``stop`` ends it) or it never starts.
* After a stop nothing moves until the next explicit command from the app. There is no
  automatic retry, resume or homing.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rcfc.app.camera import Camera, CameraFrame, encode_jpeg
from rcfc.app.store import Photo, Store
from rcfc.config import OperationalMode
from rcfc.log import get_logger
from rcfc.perception.servo import WATCH_POSE
from rcfc.perception.types import Detection
from rcfc.robot.errors import RobotError
from rcfc.robot.trajectory import min_jerk_duration
from rcfc.robot.types import ArmState, ArmStatus
from rcfc.safety.guard import SafetyGuard

log = get_logger(__name__)

MONITOR_HZ = 50.0
STANDSTILL_RAD_S = 0.05  # all joints slower than this: "standing still"
STANDSTILL_TIMEOUT_S = 3.0
# Moves commanded by the app use this fraction of the mode's velocity limit, so they stay
# clearly inside what the guard accepts.
VELOCITY_MARGIN = 0.8
MIN_MOVE_S = 0.4


class Cancelled(Exception):
    """The running job was cancelled (Stop, or shutdown)."""


class BusyError(Exception):
    """Another job is running."""


@dataclass
class Job:
    id: int
    name: str
    started_at: float  # unix time
    cancel: threading.Event = field(default_factory=threading.Event)
    state: str = "running"  # running | done | failed | cancelled
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    thread: threading.Thread | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "started_at": self.started_at,
            "message": self.message,
            "result": self.result,
        }


class EventBus:
    """Fan-out of JSON events to WebSocket clients (asyncio queues), from any thread."""

    def __init__(self, history: int = 50) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict]]] = []
        self.recent: deque[dict[str, Any]] = deque(maxlen=history)

    def subscribe(self) -> asyncio.Queue[dict]:
        queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append((asyncio.get_running_loop(), queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict]) -> None:
        with self._lock:
            self._subscribers = [(lp, q) for lp, q in self._subscribers if q is not queue]

    def publish(self, event: dict[str, Any]) -> None:
        event = {"time": time.time(), **event}
        with self._lock:
            self.recent.append(event)
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            try:
                loop.call_soon_threadsafe(_put_nowait, queue, event)
            except RuntimeError:  # loop closed: the client is gone
                self.unsubscribe(queue)


def _put_nowait(queue: asyncio.Queue[dict], event: dict) -> None:
    if queue.full():  # a stalled client loses old events, never blocks the robot
        queue.get_nowait()
    queue.put_nowait(event)


class Runtime:
    def __init__(
        self,
        arm: SafetyGuard,
        camera: Camera,
        store: Store,
        mode: OperationalMode,
    ) -> None:
        self.arm = arm
        self.camera = camera
        self.store = store
        self.mode = mode
        self.events = EventBus()
        self._arm_lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._job: Job | None = None
        self._last_job: Job | None = None
        self._job_ids = itertools.count(1)
        self._status: ArmStatus | None = None
        self._status_lock = threading.Lock()
        self._monitor: threading.Thread | None = None
        self._running = False
        self._stop_watch: dict[str, Any] | None = None
        self.last_stop: dict[str, Any] | None = None
        self._last_fault_code: str | None = None
        # Newest detections to draw on the live view (set by Find My Cat).
        self._overlay: tuple[float, list[Detection], Detection | None] | None = None
        self._live_cache: tuple[int, float, bytes] | None = None
        self._live_lock = threading.Lock()
        # Find My Cat (``rcfc.app.find.FindMyCat``), set by ``rcfc serve``.
        self.finder: Any = None
        self.started_at = time.time()

    # -- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        with self._arm_lock:
            self.arm.connect()  # never moves the arm
        self.camera.start()
        self._running = True
        self._monitor = threading.Thread(target=self._monitor_loop, name="monitor", daemon=True)
        self._monitor.start()
        self.store.add_event("server_start", {"mode": str(self.mode), **self._backend_info()})
        log.info("runtime started", extra={"data": self._backend_info()})

    def close(self) -> None:
        self.stop(source="shutdown")
        job = self._job
        if job is not None and job.thread is not None:
            job.thread.join(timeout=3.0)
        self._running = False
        if self._monitor is not None:
            self._monitor.join(timeout=2.0)
        self.camera.close()
        with self._arm_lock:
            self.arm.disconnect()
        self.store.add_event("server_stop", {})

    # -- status ----------------------------------------------------------------------------

    def arm_status(self) -> ArmStatus:
        with self._status_lock:
            status = self._status
        if status is None:
            with self._arm_lock:
                status = self.arm.get_status()
        return status

    def joint_positions(self) -> tuple[float, ...] | None:
        js = self.arm_status().joint_state
        return js.positions_rad if js is not None else None

    def status(self) -> dict[str, Any]:
        st = self.arm_status()
        caps = self.arm.capabilities
        joints = None
        if st.joint_state is not None:
            joints = {
                name: round(q, 4)
                for name, q in zip(caps.joint_names, st.joint_state.positions_rad, strict=True)
            }
        job = self._job or self._last_job
        policy = self.arm.policy
        return {
            "mode": str(self.mode),
            "arm": {
                "backend": caps.backend,
                "physical": caps.is_physical,
                "state": str(st.state),
                "joints_rad": joints,
                "fault": (
                    {"code": st.fault.code, "message": st.fault.message} if st.fault else None
                ),
            },
            "policy": {
                "motion_allowed": policy.motion_allowed,
                "velocity_scale": policy.velocity_scale,
                "play_allowed": policy.play_allowed,
            },
            "job": job.to_json() if job is not None else None,
            "camera": self.camera.info(),
            "photos": self.store.count_photos(),
            "last_stop": self.last_stop,
            "uptime_s": round(time.time() - self.started_at, 1),
        }

    def _backend_info(self) -> dict[str, Any]:
        caps = self.arm.capabilities
        return {"backend": caps.backend, "physical": caps.is_physical, "camera": self.camera.name}

    # -- stop ------------------------------------------------------------------------------

    def stop(self, source: str = "app") -> dict[str, Any]:
        """Cancel the job and stop the arm. Always succeeds; never raises."""
        t0 = time.perf_counter()
        job = self._job
        if job is not None:
            job.cancel.set()
        with self._arm_lock:
            self.arm.stop()  # SafetyGuard.stop never raises
            command_ms = (time.perf_counter() - t0) * 1000
            try:
                status = self.arm.get_status()
                with self._status_lock:
                    self._status = status  # don't report the old "moving" state
            except Exception:
                log.exception("status after stop failed")
        info = {
            "source": source,
            "command_ms": round(command_ms, 2),
            "job_cancelled": job.name if job is not None else None,
        }
        self._stop_watch = {"t0": t0, **info}
        self.last_stop = {**info, "standstill_ms": None, "time": time.time()}
        self.events.publish({"type": "stop", **info})
        log.info("stop", extra={"data": info})
        return info

    # -- jobs ------------------------------------------------------------------------------

    @property
    def job(self) -> Job | None:
        return self._job

    def start_job(self, name: str, fn: Callable[[Job], dict[str, Any] | None]) -> Job:
        """Run ``fn(job)`` in a thread. One job at a time: raises ``BusyError``."""
        with self._job_lock:
            if self._job is not None:
                raise BusyError(f"'{self._job.name}' is running; press Stop first")
            job = Job(next(self._job_ids), name, time.time())
            self._job = job
        job.thread = threading.Thread(target=self._run_job, args=(job, fn), daemon=True)
        self.events.publish({"type": "job", "job": job.to_json()})
        job.thread.start()
        return job

    def _run_job(self, job: Job, fn: Callable[[Job], dict[str, Any] | None]) -> None:
        try:
            result = fn(job)
            job.result = result or {}
            job.state = "done"
        except Cancelled:
            job.state = "cancelled"
            job.message = "stopped"
        except RobotError as exc:
            job.state = "failed"
            job.message = str(exc)
            log.warning("job failed", extra={"data": {"job": job.name, "error": str(exc)}})
        except Exception as exc:
            job.state = "failed"
            job.message = f"internal error: {exc}"
            log.exception("job crashed")
        finally:
            if job.state != "cancelled" and job.state != "done":
                # A failed job leaves the arm holding still, never half-way through a move.
                with self._arm_lock:
                    self.arm.stop()
            with self._job_lock:
                self._job = None
                self._last_job = job
            self.store.add_event(
                f"job_{job.state}", {"job": job.name, "message": job.message, **job.result}
            )
            self.events.publish({"type": "job", "job": job.to_json()})

    # -- motion (for jobs) -----------------------------------------------------------------

    def move_to(
        self, target_rad: Sequence[float], job: Job, timeout_s: float | None = None
    ) -> None:
        """Move to ``target_rad`` (all joints) through the guard and wait until done.

        Raises ``Cancelled`` if the job is cancelled before or during the move,
        ``CommandRejectedError`` if the guard refuses it, ``RobotFaultError`` on a fault."""
        target = tuple(float(v) for v in target_rad)
        with self._arm_lock:
            if job.cancel.is_set():
                raise Cancelled
            current = self.arm.get_joint_positions()
            duration = min_jerk_duration(
                current,
                target,
                self.arm.capabilities.joints,
                velocity_scale=self.arm.policy.velocity_scale * VELOCITY_MARGIN,
                minimum_s=MIN_MOVE_S,
            )
            self.arm.move_joints(target, duration)
        self.wait_idle(job, duration + (timeout_s if timeout_s is not None else 2.0))

    def wait_idle(self, job: Job, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            if job.cancel.is_set():
                raise Cancelled
            with self._arm_lock:
                status = self.arm.get_status()
            if status.state is ArmState.IDLE:
                return
            if status.state is ArmState.FAULT:
                raise RobotError(f"arm fault: {status.fault.message if status.fault else '?'}")
            if status.state is ArmState.DISCONNECTED:
                raise RobotError("arm disconnected")
            if time.monotonic() > deadline:
                raise RobotError("motion did not finish in time")
            time.sleep(0.01)

    def ready_pose_target(self) -> tuple[float, ...]:
        """WATCH_POSE (forearm level, camera 15 deg down) for the three arm joints; any
        further joints (the gripper) keep their current position."""
        current = self.joint_positions()
        if current is None:
            raise RobotError("arm is not connected")
        n = min(len(WATCH_POSE), len(current))
        return (*WATCH_POSE[:n], *current[n:])

    def start_ready_pose(self) -> Job:
        def run(job: Job) -> dict[str, Any]:
            self.move_to(self.ready_pose_target(), job)
            return {}

        return self.start_job("ready_pose", run)

    def clear_fault(self) -> None:
        with self._arm_lock:
            self.arm.clear_fault()  # never moves the arm
        self.store.add_event("fault_cleared", {})
        self.events.publish({"type": "fault_cleared"})

    # -- photos ----------------------------------------------------------------------------

    def capture(
        self,
        trigger: str = "manual",
        detection: Detection | None = None,
        frame: CameraFrame | None = None,
    ) -> Photo:
        """Save ``frame`` (default: the newest) as a photo, without overlays."""
        frame = frame or self.camera.latest()
        if frame is None:
            raise RuntimeError("no camera frame yet")
        photo = self.store.add_photo(
            self.camera.jpeg(frame),
            width=frame.width,
            height=frame.height,
            trigger=trigger,
            camera=self.camera.name,
            simulated=self.camera.simulated,
            confidence=detection.confidence if detection is not None else None,
            bbox=detection.xyxy if detection is not None else None,
        )
        self.events.publish({"type": "photo", "photo": photo.to_json()})
        log.info("photo captured", extra={"data": {"id": photo.id, "trigger": trigger}})
        return photo

    # -- live view -------------------------------------------------------------------------

    def set_overlay(self, detections: list[Detection], target: Detection | None) -> None:
        self._overlay = (time.monotonic(), list(detections), target)

    def live_jpeg(self, frame: CameraFrame) -> bytes:
        """JPEG for the live view: the frame plus recent detections (drawn for 0.5 s)."""
        overlay = self._overlay
        if overlay is None or time.monotonic() - overlay[0] > 0.5:
            return self.camera.jpeg(frame)
        with self._live_lock:
            cache = self._live_cache
            if cache is not None and cache[0] == frame.index and cache[1] == overlay[0]:
                return cache[2]
            data = encode_jpeg(
                draw_overlay(frame.image, overlay[1], overlay[2]), self.camera.jpeg_quality
            )
            self._live_cache = (frame.index, overlay[0], data)
            return data

    # -- monitor ---------------------------------------------------------------------------

    def _monitor_loop(self) -> None:
        period = 1.0 / MONITOR_HZ
        while self._running:
            try:
                with self._arm_lock:
                    status = self.arm.get_status()
                    with self._status_lock:  # inside the arm lock: never older than a stop
                        self._status = status
                self._check_standstill(status)
                self._check_fault(status)
            except Exception:
                log.exception("monitor error")
            time.sleep(period)

    def _check_standstill(self, status: ArmStatus) -> None:
        watch = self._stop_watch
        if watch is None:
            return
        elapsed = time.perf_counter() - watch["t0"]
        js = status.joint_state
        still = js is None or js.velocities_rad_s is None
        if not still and js is not None and js.velocities_rad_s is not None:
            still = float(np.max(np.abs(js.velocities_rad_s))) < STANDSTILL_RAD_S
        if still or elapsed > STANDSTILL_TIMEOUT_S:
            self._stop_watch = None
            standstill_ms = round(elapsed * 1000, 1) if still else None
            data = {
                "source": watch["source"],
                "command_ms": watch["command_ms"],
                "standstill_ms": standstill_ms,
                "resolution_ms": round(1000 / MONITOR_HZ, 1),
                "backend": self.arm.capabilities.backend,
            }
            self.last_stop = {**data, "time": time.time()}
            self.store.add_event("stop", data)
            self.events.publish({"type": "stopped", **data})

    def _check_fault(self, status: ArmStatus) -> None:
        code = status.fault.code if status.fault is not None else None
        if code != self._last_fault_code:
            self._last_fault_code = code
            if status.fault is not None:
                data = {"code": status.fault.code, "message": status.fault.message}
                self.store.add_event("fault", data)
                self.events.publish({"type": "fault", **data})


def draw_overlay(
    image: np.ndarray, detections: Sequence[Detection], target: Detection | None
) -> np.ndarray:
    import cv2

    img = image.copy()
    h, w = img.shape[:2]
    cv2.circle(img, (w // 2, h // 2), 64, (255, 255, 255), 1, cv2.LINE_AA)
    for det in detections:
        color = (60, 200, 60) if det is target else (160, 160, 160)
        p1, p2 = (round(det.x1), round(det.y1)), (round(det.x2), round(det.y2))
        cv2.rectangle(img, p1, p2, color, 2)
        cv2.putText(
            img,
            f"cat {det.confidence:.2f}",
            (p1[0], max(p1[1] - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return img
