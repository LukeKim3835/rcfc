"""Build the configured robot backend, always wrapped in the SafetyGuard."""

from __future__ import annotations

from rcfc.config import Config, RobotBackend
from rcfc.robot.clock import Clock
from rcfc.robot.collision import CollisionChecker
from rcfc.robot.mock import MockRobotArm
from rcfc.safety.guard import SafetyGuard

ROARM_JOINT_NAMES = ("base", "shoulder", "elbow", "gripper")


def create_robot(config: Config, clock: Clock | None = None) -> SafetyGuard:
    """Return a guarded, not yet connected arm for ``config``.

    There is deliberately no way to get an unguarded arm from configuration.
    """
    joints = [j.to_limit() for j in config.robot.joints]
    backend = config.robot.backend
    if backend is RobotBackend.MOCK:
        arm = MockRobotArm(joints, clock=clock)
    elif backend is RobotBackend.MUJOCO:
        try:
            from rcfc.sim.arm import MuJoCoRobotArm
        except ImportError as exc:
            raise RuntimeError(
                "the 'mujoco' backend needs the optional MuJoCo dependency: uv sync --extra sim"
            ) from exc
        arm = MuJoCoRobotArm(joints, clock=clock)
    elif backend is RobotBackend.WAVESHARE:
        # Config validation already required every explicit opt-in; check again here so
        # that a future refactor cannot silently skip it.
        if not config.physical_actuation_enabled:
            raise RuntimeError("physical actuation is not enabled in the configuration")
        raise NotImplementedError("the Waveshare backend arrives in Milestone 5")
    else:  # pragma: no cover - exhaustive over RobotBackend
        raise ValueError(f"unknown backend {backend}")

    # The collision model describes the RoArm-M2-S; use it whenever the configured joints
    # are that arm's joints.
    checker = CollisionChecker() if arm.capabilities.joint_names == ROARM_JOINT_NAMES else None
    return SafetyGuard(
        arm,
        config.mode,
        unattended_motion_validated=config.robot.unattended_motion_validated,
        collision_checker=checker,
    )
