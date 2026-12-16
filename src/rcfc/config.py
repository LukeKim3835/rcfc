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


class RobotConfig(_Section):
    backend: RobotBackend = RobotBackend.MOCK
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


class Config(_Section):
    mode: OperationalMode = OperationalMode.SIMULATION
    robot: RobotConfig = Field(default_factory=RobotConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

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
            if not self.robot.serial_port:
                raise ValueError("the 'waveshare' backend requires robot.serial_port to be set")
        elif self.robot.allow_physical_actuation:
            raise ValueError(
                f"robot.allow_physical_actuation = true has no meaning with the "
                f"'{backend}' backend; remove it to avoid a misleading configuration"
            )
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
