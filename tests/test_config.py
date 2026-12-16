from pathlib import Path

import pytest

from rcfc.config import (
    CONFIG_ENV_VAR,
    Config,
    ConfigError,
    OperationalMode,
    RobotBackend,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_safe() -> None:
    config = Config()
    assert config.mode is OperationalMode.SIMULATION
    assert config.robot.backend is RobotBackend.MOCK
    assert config.robot.allow_physical_actuation is False
    assert config.physical_actuation_enabled is False


def test_load_without_path_or_env_returns_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    assert load_config() == Config()


def test_repository_default_file_matches_builtin_defaults() -> None:
    assert load_config(REPO_ROOT / "configs" / "default.toml") == Config()


def test_hardware_example_is_rejected_until_verified_limits_are_added() -> None:
    with pytest.raises(ConfigError, match=r"robot\.joints"):
        load_config(REPO_ROOT / "configs" / "hardware_test.example.toml")


HARDWARE_JOINTS = """
[[robot.joints]]
name = "j1"
lower_rad = -1.0
upper_rad = 1.0
max_velocity_rad_s = 0.5
"""


def test_complete_hardware_config_enables_actuation(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        'mode = "hardware_test"\n[robot]\nbackend = "waveshare"\n'
        'allow_physical_actuation = true\nserial_port = "COM3"\n' + HARDWARE_JOINTS,
    )
    config = load_config(path)
    assert config.physical_actuation_enabled is True
    assert [j.name for j in config.robot.joints] == ["j1"]


def test_load_from_file(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        """
        mode = "simulation"
        [robot]
        backend = "mujoco"
        [logging]
        level = "DEBUG"
        """,
    )
    config = load_config(path)
    assert config.robot.backend is RobotBackend.MUJOCO
    assert config.logging.level == "DEBUG"


def test_env_var_selects_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path, '[robot]\nbackend = "mujoco"\n')
    monkeypatch.setenv(CONFIG_ENV_VAR, str(path))
    assert load_config().robot.backend is RobotBackend.MUJOCO


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, "[robot]\nalow_physical_actuation = true\n")
    with pytest.raises(ConfigError, match="alow_physical_actuation"):
        load_config(path)


def test_invalid_value_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, 'mode = "turbo"\n')
    with pytest.raises(ConfigError, match="mode"):
        load_config(path)


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_malformed_toml_raises_config_error(tmp_path: Path) -> None:
    path = write(tmp_path, "mode = \n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        (
            'mode = "simulation"\n[robot]\nbackend = "waveshare"\n'
            'allow_physical_actuation = true\nserial_port = "COM3"\n',
            "cannot be used in 'simulation' mode",
        ),
        (
            'mode = "hardware_test"\n[robot]\nbackend = "waveshare"\nserial_port = "COM3"\n',
            "allow_physical_actuation",
        ),
        (
            'mode = "hardware_test"\n[robot]\nbackend = "waveshare"\n'
            "allow_physical_actuation = true\n" + HARDWARE_JOINTS,
            "serial_port",
        ),
        (
            'mode = "hardware_test"\n[robot]\nbackend = "waveshare"\n'
            'allow_physical_actuation = true\nserial_port = "COM3"\n',
            "unverified",
        ),
        (
            '[robot]\nbackend = "mock"\nallow_physical_actuation = true\n',
            "has no meaning",
        ),
    ],
)
def test_physical_actuation_requires_every_explicit_opt_in(
    tmp_path: Path, toml: str, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, toml))


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        ("", "must not be empty"),
        (HARDWARE_JOINTS + HARDWARE_JOINTS, "unique"),
        (HARDWARE_JOINTS.replace("upper_rad = 1.0", "upper_rad = -2.0"), "lower_rad"),
        (HARDWARE_JOINTS.replace("0.5", "0.0"), "max_velocity"),
    ],
)
def test_invalid_joint_limits_are_rejected(tmp_path: Path, joints: str, message: str) -> None:
    body = "[robot]\njoints = []\n" if joints == "" else joints
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, body))


def test_default_joints_are_the_roarm_m2s_vendor_values() -> None:
    joints = Config().robot.joints
    assert [j.name for j in joints] == ["base", "shoulder", "elbow", "gripper"]
    for joint in joints:
        assert joint.to_limit().contains(0.0)
        assert joint.max_velocity_rad_s == pytest.approx(4.18)


def test_config_is_immutable() -> None:
    config = Config()
    with pytest.raises(ValueError, match="frozen"):
        config.mode = OperationalMode.HARDWARE_TEST  # type: ignore[misc]
