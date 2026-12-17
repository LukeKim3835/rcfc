"""Which detection is "the" cat, and where it is going.

``TargetSelector`` turns each frame's detections into at most one target:

* with tracker ids (ByteTrack via ``YoloCatDetector.track``) it keeps following the same
  id while it is reported;
* without ids, or when the id disappears, it takes the detection closest to where the
  target is expected, if that lies inside a gate (so a false positive elsewhere in the
  image does not steal the camera);
* after ``reacquire_after_s`` without a match it looks for a new target: the best
  detection (highest confidence x sqrt(area)) becomes a candidate, and the candidate is
  confirmed once it has been seen in ``confirm_frames`` frames, each inside the gate of
  the previous sighting. A one-frame false positive is never confirmed.

``ConstantVelocityFilter`` is an alpha-beta filter (a steady-state Kalman filter for a
constant-velocity model): it smooths noisy positions, estimates velocity and predicts
the position at a later time, which is how measurement latency is compensated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rcfc.perception.types import Detection


@dataclass
class TargetSelector:
    gate_scale: float = 1.5  # gate radius = gate_scale x box diagonal (px)
    min_gate_px: float = 40.0
    reacquire_after_s: float = 0.5
    confirm_frames: int = 3
    track_id: int | None = field(default=None, init=False)
    _candidate: Detection | None = field(default=None, init=False)
    _candidate_count: int = field(default=0, init=False)
    _candidate_time_s: float = field(default=-math.inf, init=False)
    last: Detection | None = field(default=None, init=False)
    last_time_s: float | None = field(default=None, init=False)

    def reset(self) -> None:
        self.track_id = None
        self.last = None
        self.last_time_s = None
        self._candidate = None
        self._candidate_count = 0

    def update(
        self,
        detections: Sequence[Detection],
        time_s: float,
        expected_center: tuple[float, float] | None = None,
    ) -> Detection | None:
        """The target among ``detections`` (None if none qualifies)."""
        chosen = self._choose(detections, time_s, expected_center)
        if chosen is not None:
            self.last = chosen
            self.last_time_s = time_s
            self.track_id = chosen.track_id
        return chosen

    def lost_for(self, time_s: float) -> float:
        return math.inf if self.last_time_s is None else time_s - self.last_time_s

    def _choose(
        self,
        detections: Sequence[Detection],
        time_s: float,
        expected: tuple[float, float] | None,
    ) -> Detection | None:
        if not detections:
            return None
        if self.track_id is not None:
            for det in detections:
                if det.track_id == self.track_id:
                    return det
        if self.last is not None and self.lost_for(time_s) <= self.reacquire_after_s:
            center = expected if expected is not None else self.last.center
            return self._nearest_in_gate(detections, self.last, center)
        return self._confirm(detections, time_s)

    def _gate(self, ref: Detection) -> float:
        return max(self.min_gate_px, self.gate_scale * math.hypot(ref.width, ref.height))

    def _nearest_in_gate(
        self, detections: Sequence[Detection], ref: Detection, center: tuple[float, float]
    ) -> Detection | None:
        best = min(detections, key=lambda d: _dist(d.center, center))
        return best if _dist(best.center, center) <= self._gate(ref) else None

    def _confirm(self, detections: Sequence[Detection], time_s: float) -> Detection | None:
        follow = None
        if self._candidate is not None and time_s - self._candidate_time_s <= 0.5:
            follow = self._nearest_in_gate(detections, self._candidate, self._candidate.center)
        if follow is not None:
            self._candidate_count += 1
        else:
            follow = max(detections, key=lambda d: d.confidence * math.sqrt(max(d.area, 1.0)))
            self._candidate_count = 1
        self._candidate, self._candidate_time_s = follow, time_s
        if self._candidate_count >= self.confirm_frames:
            self._candidate = None
            self._candidate_count = 0
            return follow
        return None


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class ConstantVelocityFilter:
    """Alpha-beta filter on a vector (e.g. a 3-D target position).

    ``alpha`` weights the new measurement in the position, ``beta`` the residual in the
    velocity (per update). Measurements may arrive late and irregularly; each carries the
    time it describes (the camera capture time), not its arrival time.
    """

    alpha: float = 0.6
    beta: float = 0.2
    max_speed: float = math.inf  # velocity estimates are clipped to this norm
    position: np.ndarray | None = field(default=None, init=False)
    velocity: np.ndarray | None = field(default=None, init=False)
    time_s: float | None = field(default=None, init=False)

    def reset(self) -> None:
        self.position = self.velocity = None
        self.time_s = None

    def update(self, measurement: Sequence[float], time_s: float) -> np.ndarray:
        z = np.asarray(measurement, dtype=float)
        if self.position is None or self.time_s is None or self.velocity is None:
            self.position, self.velocity, self.time_s = z.copy(), np.zeros_like(z), time_s
            return self.position.copy()
        dt = time_s - self.time_s
        if dt <= 0:  # out-of-order or duplicate: treat as a refinement of the current state
            self.position = self.position + self.alpha * (z - self.position)
            return self.position.copy()
        predicted = self.position + self.velocity * dt
        residual = z - predicted
        self.position = predicted + self.alpha * residual
        self.velocity = self.velocity + (self.beta / dt) * residual
        speed = float(np.linalg.norm(self.velocity))
        if speed > self.max_speed:
            self.velocity *= self.max_speed / speed
        self.time_s = time_s
        return self.position.copy()

    def predict(self, time_s: float) -> np.ndarray | None:
        if self.position is None or self.time_s is None or self.velocity is None:
            return None
        return self.position + self.velocity * max(time_s - self.time_s, 0.0)
