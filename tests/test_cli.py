from pathlib import Path

import pytest

from rcfc import __version__
from rcfc.cli import main


def test_info_with_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # keep runs/logs out of the repository
    monkeypatch.delenv("RCFC_CONFIG", raising=False)
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "mode:               simulation" in out
    assert "physical actuation: disabled" in out


def test_info_reports_invalid_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('mode = "turbo"\n', encoding="utf-8")
    assert main(["info", "--config", str(bad)]) == 2
    assert "invalid configuration" in capsys.readouterr().err


def test_check_env_runs_without_optional_dependencies(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-env"]) == 0
    out = capsys.readouterr().out
    assert f"rcfc     {__version__}" in out
    assert "mujoco" in out


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["simulation", "unattended_monitoring"])
def test_mock_demo(mode: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mock-demo", "--mode", mode]) == 0
    out = capsys.readouterr().out
    assert "REJECTED" in out
    assert "no automatic homing" in out


@pytest.mark.sim
def test_sim_demo(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("mujoco")
    assert main(["sim-demo"]) == 0
    out = capsys.readouterr().out
    assert out.count("reached") == 5
    assert "REJECTED: collision at t=" in out  # the deliberate move into the table


def test_fk_and_ik_round_trip(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fk", "0.3", "0.2", "1.4"]) == 0
    assert "tcp position" in capsys.readouterr().out
    assert main(["ik", "0.3", "0.1", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "within limits" in out
    assert main(["ik", "2.0", "0.0", "0.0"]) == 1


@pytest.mark.sim
def test_sim_view_opens_the_viewer_on_the_project_model(monkeypatch, capsys) -> None:
    viewer = pytest.importorskip("mujoco.viewer")
    opened = {}
    monkeypatch.setattr(viewer, "launch", lambda model, data: opened.update(model=model, data=data))
    assert main(["sim-view", "--boxes"]) == 0
    assert opened["model"].nmesh == 0
    assert opened["model"].camera("wrist_camera").id >= 0
    assert list(opened["data"].ctrl) == pytest.approx([0.0, 0.0, 1.5708, 0.0])
    assert "Control" in capsys.readouterr().out


def test_servo_sim_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["servo-sim", "--duration", "5", "--latency", "0.1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SIMULATION")
    assert "cat in view" in out


def test_servo_sim_compare(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["servo-sim", "--duration", "3", "--compare", "none"]) == 0
    out = capsys.readouterr().out
    assert "compensation: predict (3.0 s simulated)" in out
    assert "compensation: none (3.0 s simulated)" in out
