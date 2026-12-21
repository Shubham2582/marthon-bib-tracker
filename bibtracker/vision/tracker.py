"""ByteTrack-style multi-object tracker with a time-aware Kalman filter.

Differences to the reference implementation, all for robustness on real
race feeds:

* Motion uses real timestamps (seconds), not frame counts, so dropped
  frames on a congested RTSP stream or variable-FPS video don't break tracks.
* Track expiry is ``max_age_seconds`` (wall/media time), independent of FPS.
* Two-stage association (high-score, then low-score detections) recovers
  runners that are partially occluded in a pack.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..config import TrackingConfig
from .types import BoxT, iou_matrix

try:  # optimal assignment when available
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover - scipy is a declared dependency
    _lsa = None


def assign(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Min-cost assignment with rejection above ``thresh``."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    if _lsa is not None:
        r, c = _lsa(cost)
        pairs = [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] <= thresh]
    else:  # greedy fallback
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(cost, axis=None):
            i, j = divmod(int(flat), cost.shape[1])
            if i in used_r or j in used_c or cost[i, j] > thresh:
                continue
            pairs.append((i, j))
            used_r.add(i)
            used_c.add(j)
    mr = {p[0] for p in pairs}
    mc = {p[1] for p in pairs}
    return pairs, [i for i in range(cost.shape[0]) if i not in mr], [j for j in range(cost.shape[1]) if j not in mc]


class KalmanXYAH:
    """Constant-velocity Kalman filter on (cx, cy, aspect, height)."""

    _std_pos = 1.0 / 20
    _std_vel = 1.0 / 160

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[z, np.zeros(4)]
        h = max(z[3], 1.0)
        std = [2 * self._std_pos * h, 2 * self._std_pos * h, 1e-2, 2 * self._std_pos * h,
               10 * self._std_vel * h, 10 * self._std_vel * h, 1e-5, 10 * self._std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov, dt_frames: float):
        dt = max(dt_frames, 1e-3)
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        h = max(mean[3], 1.0)
        std = [self._std_pos * h, self._std_pos * h, 1e-2, self._std_pos * h,
               self._std_vel * h, self._std_vel * h, 1e-5, self._std_vel * h]
        Q = np.diag(np.square(std)) * dt
        return F @ mean, F @ cov @ F.T + Q

    def update(self, mean, cov, z):
        H = np.eye(4, 8)
        h = max(mean[3], 1.0)
        R = np.diag(np.square([self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]))
        S = H @ cov @ H.T + R
        K = cov @ H.T @ np.linalg.inv(S)
        mean = mean + K @ (z - H @ mean)
        cov = (np.eye(8) - K @ H) @ cov
        return mean, cov


def xyxy_to_xyah(b: BoxT) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def xyah_to_xyxy(m: np.ndarray) -> BoxT:
    cx, cy, a, h = m[:4]
    h = max(h, 1.0)
    w = max(a * h, 1.0)
    return (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))


@dataclass(eq=False)  # identity semantics; arrays make field equality ambiguous
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    first_time: float
    last_time: float
    hits: int = 1
    confirmed: bool = False
    det_box: BoxT = (0, 0, 0, 0)
    payload: dict = field(default_factory=dict)  # caller data (bib reads etc.)

    @property
    def box(self) -> BoxT:
        return xyah_to_xyxy(self.mean)


class ByteTracker:
    _FRAME_DT = 1.0 / 25.0  # nominal unit for the motion model

    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self.kf = KalmanXYAH()
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)
        self._last_time: float | None = None

    def reset(self) -> None:
        self.tracks.clear()
        self._last_time = None

    def update(
        self, boxes: list[BoxT], scores: list[float], timestamp: float
    ) -> tuple[list[tuple[Track, int]], list[Track]]:
        """Advance to ``timestamp``.

        Returns ``(active, removed)`` where ``active`` holds ``(track,
        det_index)`` for every confirmed track matched this frame and
        ``removed`` the tracks that expired (their final state).
        """
        dt = 1.0 if self._last_time is None else max((timestamp - self._last_time) / self._FRAME_DT, 1e-3)
        self._last_time = timestamp
        for t in self.tracks:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov, dt)

        b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        s = np.asarray(scores, dtype=np.float32).reshape(-1)
        hi = np.where(s >= self.cfg.high_thresh)[0]
        lo = np.where((s >= self.cfg.low_thresh) & (s < self.cfg.high_thresh))[0]

        matched: list[tuple[Track, int]] = []
        tb = np.asarray([t.box for t in self.tracks], dtype=np.float32).reshape(-1, 4)

        # stage 1: all tracks vs high-score detections (cost = 1 - IoU)
        cost = 1.0 - iou_matrix(tb, b[hi])
        pairs, ut, ud = assign(cost, 1.0 - self.cfg.match_iou)
        for ti, di in pairs:
            matched.append((self.tracks[ti], int(hi[di])))
        remain_tracks = [self.tracks[i] for i in ut]
        unmatched_hi = [int(hi[i]) for i in ud]

        # stage 2: leftover *confirmed* tracks vs low-score detections
        cand = [t for t in remain_tracks if t.confirmed]
        if cand and len(lo):
            tb2 = np.asarray([t.box for t in cand], dtype=np.float32)
            cost2 = 1.0 - iou_matrix(tb2, b[lo])
            pairs2, _, _ = assign(cost2, 0.5)
            for ti, di in pairs2:
                matched.append((cand[ti], int(lo[di])))

        for t, di in matched:
            box = tuple(float(v) for v in b[di])
            t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(box))
            t.score = float(s[di])
            t.last_time = timestamp
            t.hits += 1
            t.det_box = box
            if t.hits >= self.cfg.min_hits:
                t.confirmed = True

        # new tracks from unmatched high-score detections
        for di in unmatched_hi:
            if s[di] < self.cfg.new_track_thresh:
                continue
            box = tuple(float(v) for v in b[di])
            mean, cov = self.kf.initiate(xyxy_to_xyah(box))
            t = Track(next(self._ids), mean, cov, float(s[di]), timestamp, timestamp, det_box=box)
            t.confirmed = self.cfg.min_hits <= 1
            self.tracks.append(t)
            matched.append((t, di))

        # expire
        removed, keep = [], []
        for t in self.tracks:
            age = timestamp - t.last_time
            if age > self.cfg.max_age_seconds or (not t.confirmed and age > 0):
                removed.append(t)
            else:
                keep.append(t)
        self.tracks = keep
        alive = {id(t) for t in keep}
        active = [(t, di) for t, di in matched if t.confirmed and id(t) in alive]
        return active, [t for t in removed if t.confirmed]

    def flush(self) -> list[Track]:
        """End of stream: return all confirmed tracks and clear state."""
        out = [t for t in self.tracks if t.confirmed]
        self.tracks = []
        return out
