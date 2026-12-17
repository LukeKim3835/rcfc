import math

import numpy as np
import pytest

from rcfc.config import Config
from rcfc.perception.servo import (
    WATCH_POSE,
    CameraIntrinsics,
    ServoGains,
    VisualServoController,
    back_project,
    camera_jacobian,
    interaction_matrix,
    project,
)
from rcfc.robot import kinematics as kin
from rcfc.sim.servo_sim import (
    Compensation,
    DetectorModel,
    EpisodeConfig,
    KinematicPlant,
    ServoEpisode,
    cat_path,
    run_episode,
    simulated_detections,
)

LIMITS = [j.to_limit() for j in Config().robot.joints]
INTR = CameraIntrinsics()


def test_intrinsics_match_the_model_camera() -> None:
    # fovy 60 deg over 480 px: f = 240 / tan(30 deg)
    assert INTR.focal_px == pytest.approx(415.69, abs=0.01)
    assert INTR.pixel(*INTR.normalized(100, 50)) == pytest.approx((100, 50))


def test_project_agrees_with_kinematics() -> None:
    q = (0.2, 0.1, 1.7)
    point = (0.9, 0.3, 0.1)
    u, v, _ = project(q, point, INTR)
    expected = kin.project_to_image(q, point, INTR.focal_px, (INTR.cx, INTR.cy))
    assert (u, v) == pytest.approx(expected)


@pytest.mark.parametrize("q", [WATCH_POSE, (0.3, 0.2, 1.4), (-0.8, -0.1, 2.0)])
def test_image_jacobian_matches_finite_differences(q: tuple[float, ...]) -> None:
    """L(x, y, Z) . J_cam(q) is the derivative of the projected pixel w.r.t. q."""
    target = np.array(back_project(q, (250.0, 300.0), INTR, plane_z=0.12))
    u, v, z = project(q, target, INTR)
    x, y = INTR.normalized(u, v)
    analytic = interaction_matrix(x, y, z) @ camera_jacobian(q) * INTR.focal_px
    numeric = np.zeros((2, 3))
    for i in range(3):
        dq = np.zeros(3)
        dq[i] = 1e-6
        up = project(np.asarray(q) + dq, target, INTR)
        down = project(np.asarray(q) - dq, target, INTR)
        numeric[:, i] = (np.array(up[:2]) - np.array(down[:2])) / 2e-6
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-3)


def test_back_project_round_trip_and_horizon() -> None:
    q = WATCH_POSE
    p = back_project(q, (300.0, 400.0), INTR, plane_z=0.0)
    assert p is not None
    assert p[2] == pytest.approx(0.0)
    assert project(q, p, INTR)[:2] == pytest.approx((300.0, 400.0))
    assert back_project(q, (320.0, 0.0), INTR, plane_z=0.0) is None  # above the horizon
    at_depth = back_project(q, (320.0, 240.0), INTR, depth_m=0.5)
    assert project(q, at_depth, INTR)[2] == pytest.approx(0.5)


def test_servo_centres_a_static_target() -> None:
    ctrl = VisualServoController(LIMITS, INTR, ServoGains(gain=3.0))
    target = np.array([0.8, 0.35, 0.12])
    q = np.array(WATCH_POSE)
    q_cmd = q.copy()
    dt = 0.02
    for _ in range(150):
        u, v, z = project(q, target, INTR)
        q_cmd = ctrl.command(q_cmd, ctrl.joint_rates(q, (u, v), z), dt)
        q = q_cmd  # ideal servo
    u, v, _ = project(q, target, INTR)
    assert math.hypot(u - INTR.cx, v - INTR.cy) < 5.0
    assert ctrl.refused == 0


def test_command_limits_velocity_range_and_collisions() -> None:
    ctrl = VisualServoController(LIMITS, INTR, velocity_scale=0.5)
    q = np.array(WATCH_POSE)
    vmax = LIMITS[0].max_velocity_rad_s * 0.5
    target = ctrl.command(q, np.array([100.0, 0.0, 0.0]), 0.02)
    assert target[0] - q[0] == pytest.approx(vmax * 0.02)
    assert ctrl.clamped == 1
    # Shoulder far forward and elbow folded down puts the forearm into the table.
    low = np.array([0.0, 1.4, 2.6])
    assert ctrl.checker.check((*low, 0.0))
    assert ctrl.command(low, np.zeros(3), 0.02).tolist() == low.tolist()
    assert ctrl.refused == 1


def test_cat_path_is_seeded_and_stays_in_front() -> None:
    a, ha = cat_path(30.0, 0.02, seed=3)
    b, _ = cat_path(30.0, 0.02, seed=3)
    np.testing.assert_array_equal(a, b)
    r = np.hypot(a[:, 0], a[:, 1])
    assert r.min() > 0.3
    assert np.abs(np.arctan2(a[:, 1], a[:, 0])).max() <= 1.6 + 1e-9
    assert len(a) == len(ha) == 1501


def test_simulated_detector_sees_a_cat_in_front() -> None:
    rng = np.random.default_rng(0)
    model = DetectorModel(detect_probability=1.0, false_positive_rate=0.0, box_noise=0.0)
    dets = simulated_detections(WATCH_POSE, (0.9, 0.0), 0.0, INTR, model, rng)
    assert len(dets) == 1
    u, _v, _ = project(WATCH_POSE, (0.9, 0.0, 0.125), INTR)
    assert abs(dets[0].center[0] - u) < 2.0
    behind = simulated_detections(WATCH_POSE, (-0.9, 0.0), 0.0, INTR, model, rng)
    assert behind == []


@pytest.mark.parametrize("comp", list(Compensation))
def test_episode_runs_and_tracks_without_latency(comp: Compensation) -> None:
    cfg = EpisodeConfig(duration_s=10.0, compensation=comp, detector=DetectorModel(latency_s=0.0))
    m = run_episode(cfg, LIMITS, KinematicPlant(LIMITS)).metrics()
    assert m["in_view"] > 0.75
    assert m["collision_refusals"] == 0


def test_prediction_beats_no_compensation_at_high_gain_and_latency() -> None:
    """The 3B finding in miniature (PERCEPTION.md): with 0.3 s latency and gain 6/s,
    uncompensated IBVS oscillates; predicting the target keeps it centred."""
    base = EpisodeConfig(
        duration_s=20.0, seed=0, gains=ServoGains(gain=6.0), detector=DetectorModel(latency_s=0.3)
    )
    none = run_episode(
        EpisodeConfig(**{**base.__dict__, "compensation": Compensation.NONE}), LIMITS
    ).metrics()
    pred = run_episode(
        EpisodeConfig(**{**base.__dict__, "compensation": Compensation.PREDICT}), LIMITS
    ).metrics()
    assert pred["centered"] > none["centered"] + 0.2
    assert pred["joint_travel_rad"] < none["joint_travel_rad"]


def test_stepping_an_episode_matches_run_episode() -> None:
    cfg = EpisodeConfig(duration_s=5.0, seed=2, detector=DetectorModel(latency_s=0.1))
    episode = ServoEpisode(cfg, LIMITS)
    states = []
    while not episode.done:
        states.append(episode.step())
    stepped = episode.result().metrics()
    assert stepped == run_episode(cfg, LIMITS).metrics()
    assert len(states) == 250
    tracked = [s for s in states if s.feature_px is not None]
    assert tracked
    assert all(s.detection is not None and s.detection_age_s >= 0.1 - 0.011 for s in tracked)
