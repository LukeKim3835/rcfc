import numpy as np
import pytest

from rcfc.perception.targeting import ConstantVelocityFilter, TargetSelector
from rcfc.perception.types import Detection


def box(cx: float, cy: float, conf: float = 0.8, tid: int | None = None, size: float = 40):
    h = size / 2
    return Detection(cx - h, cy - h, cx + h, cy + h, conf, track_id=tid)


def test_new_target_needs_confirmation() -> None:
    sel = TargetSelector(confirm_frames=3)
    assert sel.update([box(100, 100)], 0.00) is None
    assert sel.update([box(104, 101)], 0.03) is None
    chosen = sel.update([box(108, 102)], 0.06)
    assert chosen is not None
    assert chosen.center == (108, 102)


def test_one_frame_false_positive_is_never_confirmed() -> None:
    sel = TargetSelector(confirm_frames=3)
    rng = np.random.default_rng(0)
    for k in range(30):
        x, y = rng.uniform(0, 640), rng.uniform(0, 480)
        assert sel.update([box(x, y)], k * 0.033) is None


def test_keeps_the_same_track_id() -> None:
    sel = TargetSelector(confirm_frames=1)
    assert sel.update([box(100, 100, tid=7)], 0.0) is not None
    chosen = sel.update([box(500, 300, 0.99, tid=8), box(400, 100, 0.5, tid=7)], 0.03)
    assert chosen is not None
    assert chosen.track_id == 7


def test_gate_rejects_far_detections_until_reacquire_time() -> None:
    sel = TargetSelector(confirm_frames=1, reacquire_after_s=0.5)
    sel.update([box(100, 100)], 0.0)
    assert sel.update([box(500, 400)], 0.1) is None  # far away, a different object
    near = sel.update([box(500, 400), box(110, 105)], 0.2)
    assert near is not None
    assert near.center == (110, 105)
    # After the reacquire time a far detection can become the target again.
    assert sel.update([box(500, 400)], 1.0) is not None


def test_gate_uses_the_expected_position() -> None:
    sel = TargetSelector(confirm_frames=1, min_gate_px=30, gate_scale=0.5)
    sel.update([box(100, 100)], 0.0)
    assert sel.update([box(300, 100)], 0.1, expected_center=(290, 100)) is not None


def test_filter_estimates_velocity_and_predicts() -> None:
    f = ConstantVelocityFilter(alpha=0.5, beta=0.3)
    assert f.predict(0.0) is None
    for k in range(60):
        t = k * 0.05
        f.update([1.0 + 0.4 * t, -0.2 * t], t)
    assert f.velocity == pytest.approx([0.4, -0.2], abs=1e-3)
    assert f.predict(3.45) == pytest.approx([1.0 + 0.4 * 3.45, -0.2 * 3.45], abs=1e-2)


def test_filter_ignores_time_going_backwards_and_caps_speed() -> None:
    f = ConstantVelocityFilter(alpha=1.0, beta=1.0, max_speed=1.0)
    f.update([0.0, 0.0], 0.0)
    f.update([10.0, 0.0], 1.0)
    assert np.linalg.norm(f.velocity) == pytest.approx(1.0)
    before = f.time_s
    f.update([5.0, 0.0], 0.5)  # late, out-of-order measurement
    assert f.time_s == before
