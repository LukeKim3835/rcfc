"""Typed, validated project configuration.

Configuration is resolved in this order (later wins):

1. Defaults defined in this module (safe: simulation mode, mock backend).
2. A TOML file, given explicitly or through the ``RCFC_CONFIG`` environment variable.

Unknown keys are rejected so that a typo such as ``alow_physical_actuation`` fails
loudly instead of being silently ignored. Physical actuation is never enabled by
default and requires several explicit settings to agree (see ``_check_actuation``).
"""

from __future__ import annotations

import os
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rcfc.robot.types import JointLimit

CONFIG_ENV_VAR = "RCFC_CONFIG"


class ConfigError(Exception):
    """Raised when configuration cannot be loaded or is invalid."""


class OperationalMode(StrEnum):
    """Operational modes from docs/SAFETY.md.

    The mode decides what the system is allowed to do. Mode-specific restrictions on
    individual commands are enforced by the safety layer (Milestone 1B); this module
    only checks that the configuration as a whole is consistent.
    """

    SIMULATION = "simulation"
    HARDWARE_TEST = "hardware_test"
    SUPERVISED_INTERACTION = "supervised_interaction"
    UNATTENDED_MONITORING = "unattended_monitoring"


class RobotBackend(StrEnum):
    """Implementations of the common robot interface."""

    MOCK = "mock"
    MUJOCO = "mujoco"
    WAVESHARE = "waveshare"

    @property
    def is_physical(self) -> bool:
        return self is RobotBackend.WAVESHARE


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JointConfig(_Section):
    name: str
    lower_rad: float
    upper_rad: float
    max_velocity_rad_s: float
    max_acceleration_rad_s2: float | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        self.to_limit()  # reuse JointLimit's checks
        return self

    def to_limit(self) -> JointLimit:
        return JointLimit(
            self.name,
            self.lower_rad,
            self.upper_rad,
            self.max_velocity_rad_s,
            self.max_acceleration_rad_s2,
        )


# Default joint limits: Waveshare RoArm-M2-S values from official sources, NOT yet
# verified on our unit (status "Vendor" in docs/HARDWARE.md, which gives the source of
# each number). Joint angles use the URDF/firmware convention documented there.
#
# * Range: the narrower of the official URDF (roarm_ws) and the firmware clamp (roarm_m2).
# * max_velocity_rad_s: 40 rpm no-load joint speed from the product page (4.19 rad/s),
#   rounded down. This is a hardware ceiling, not a comfortable speed: each operational
#   mode scales it down further (rcfc.safety.modes).
#
# The physical backend still refuses to start unless limits are set explicitly in the
# config file, after they have been checked on the real arm (Milestone 5).
VENDOR_MAX_VELOCITY_RAD_S = 4.18
_VENDOR_JOINTS = (
    JointConfig(
        name="base",
        lower_rad=-3.1416,
        upper_rad=3.1416,
        max_velocity_rad_s=VENDOR_MAX_VELOCITY_RAD_S,
    ),
    JointConfig(
        name="shoulder",
        lower_rad=-1.5708,
        upper_rad=1.5708,
        max_velocity_rad_s=VENDOR_MAX_VELOCITY_RAD_S,
    ),
    JointConfig(
        name="elbow",
        lower_rad=-0.7854,
        upper_rad=2.95,
        max_velocity_rad_s=VENDOR_MAX_VELOCITY_RAD_S,
    ),
    JointConfig(
        name="gripper",
        lower_rad=0.0,
        upper_rad=1.5,
        max_velocity_rad_s=VENDOR_MAX_VELOCITY_RAD_S,
    ),
)


class RobotConfig(_Section):
    backend: RobotBackend = RobotBackend.MOCK
    joints: tuple[JointConfig, ...] = _VENDOR_JOINTS
    # Set to true only after unattended motion has been validated on the real arm
    # (docs/SAFETY.md). Has no effect on simulated backends.
    unattended_motion_validated: bool = False
    # Must be set deliberately, together with a non-simulation mode, before the
    # physical backend may move the arm.
    allow_physical_actuation: bool = False
    # Serial port of the arm, e.g. "COM3" on Windows. None means "not configured";
    # the port is never guessed or auto-detected.
    serial_port: str | None = None


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    # Directory for structured JSON-lines logs. None disables file logging.
    directory: Path | None = Path("runs/logs")


class PathsConfig(_Section):
    # Root for generated data (photos, experiment results). Git-ignored.
    data_dir: Path = Path("data")


class PerceptionConfig(_Section):
    # Ultralytics weights: a file path, or an official name (e.g. "yolo26n.pt") that is
    # downloaded once into model_dir. Pretrained on COCO; only the "cat" class is used.
    model: str = "yolo26n.pt"
    model_dir: Path = Path("data/models")
    # Detections below this confidence are dropped. Chosen from the 3A evaluation
    # (docs/PERCEPTION.md); lower it to find more cats at the cost of false alarms.
    confidence_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    # Network input size in pixels (multiple of 32).
    image_size: int = Field(default=640, ge=160, le=1280, multiple_of=32)
    # "auto" (CUDA if available, else CPU), "cpu", or a CUDA device such as "cuda:0".
    device: str = "auto"


class AppConfig(_Section):
    """Phone app backend (``rcfc serve``, docs/APP.md)."""

    # 0.0.0.0 listens on every network interface, so a phone on the same Wi-Fi can
    # connect. Use 127.0.0.1 to allow this computer only. Never forward the port on the
    # router: the app is meant for the home LAN only.
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    # Shared access token. Leave unset: one is generated on the first run and stored in
    # <data_dir>/app/token.txt. $RCFC_APP_TOKEN overrides both.
    token: str | None = None
    jpeg_quality: int = Field(default=80, ge=30, le=100)


class Config(_Section):
    mode: OperationalMode = OperationalMode.SIMULATION
    robot: RobotConfig = Field(default_factory=RobotConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    app: AppConfig = Field(default_factory=AppConfig)

    @model_validator(mode="after")
    def _check_actuation(self) -> Self:
        backend = self.robot.backend
        if backend.is_physical:
            if self.mode is OperationalMode.SIMULATION:
                raise ValueError(
                    "the physical 'waveshare' backend cannot be used in 'simulation' mode; "
                    "use the 'mock' or 'mujoco' backend, or select a hardware mode explicitly"
                )
            if not self.robot.allow_physical_actuation:
                raise ValueError(
                    "the 'waveshare' backend requires robot.allow_physical_actuation = true"
                )
            if "joints" not in self.robot.model_fields_set:
                raise ValueError(
                    "the 'waveshare' backend requires [[robot.joints]] limits set explicitly "
                    "from values verified on the real arm; the built-in limits are unverified "
                    "vendor values"
                )
            if not self.robot.serial_port:
                raise ValueError("the 'waveshare' backend requires robot.serial_port to be set")
        elif self.robot.allow_physical_actuation:
            raise ValueError(
                f"robot.allow_physical_actuation = true has no meaning with the "
                f"'{backend}' backend; remove it to avoid a misleading configuration"
            )
        names = [j.name for j in self.robot.joints]
        if len(set(names)) != len(names):
            raise ValueError(f"robot.joints names must be unique, got {names}")
        if not names:
            raise ValueError("robot.joints must not be empty")
        return self

    @property
    def physical_actuation_enabled(self) -> bool:
        """True only when every explicit opt-in for moving real hardware is present."""
        return self.robot.backend.is_physical and self.robot.allow_physical_actuation


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load configuration from ``path``, ``$RCFC_CONFIG``, or defaults (in that order)."""
    if path is None:
        env_path = os.environ.get(CONFIG_ENV_VAR)
        path = env_path or None

    if path is None:
        return Config()

    file_path = Path(path)
    try:
        with file_path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {file_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {file_path}: {exc}") from exc

    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration in {file_path}:\n{exc}") from exc
