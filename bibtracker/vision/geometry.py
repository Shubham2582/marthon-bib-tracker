"""Camera geometry: timing lines, crossing direction and ground-plane mapping.

All image coordinates in camera configuration are *normalised* (0..1 of frame
width/height) so a configuration survives a resolution change of the feed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]


class LineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p1: Point
    p2: Point
    direction: Literal["any", "positive", "negative"] = Field(
        "any", description="positive = moving to the right-hand side of p1->p2"
    )
    tolerance: float = Field(0.02, ge=0, le=0.5, description="line extension beyond its ends (normalised)")

    @field_validator("p1", "p2")
    @classmethod
    def _norm(cls, v: Point) -> Point:
        if not (-0.5 <= v[0] <= 1.5 and -0.5 <= v[1] <= 1.5):
            raise ValueError("line points must be normalised (0..1) image coordinates")
        return (float(v[0]), float(v[1]))

    @model_validator(mode="after")
    def _len(self) -> LineConfig:
        if np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]) < 1e-3:
            raise ValueError("line endpoints must differ")
        return self


class CalibrationConfig(BaseModel):
    """>=4 image points (normalised) and their ground positions in metres."""

    model_config = ConfigDict(extra="forbid")

    image_points: list[Point] = Field(min_length=4)
    world_points: list[Point] = Field(min_length=4)

    @model_validator(mode="after")
    def _pairs(self) -> CalibrationConfig:
        if len(self.image_points) != len(self.world_points):
            raise ValueError("image_points and world_points must have the same length")
        H, _ = cv2.findHomography(np.float32(self.image_points), np.float32(self.world_points), 0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError("calibration points are degenerate (collinear or duplicated)")
        return self


class CameraGeometryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line: LineConfig | None = None
    calibration: CalibrationConfig | None = None
    roi: list[Point] | None = Field(None, description="optional polygon; detections outside are ignored")
    anchor: Literal["bottom", "center"] = "bottom"


@dataclass
class Crossing:
    alpha: float  # 0..1 along the movement segment
    side_from: int
    side_to: int


class CameraGeometry:
    def __init__(self, cfg: CameraGeometryConfig | None, width: int, height: int) -> None:
        self.cfg = cfg or CameraGeometryConfig()
        self.width, self.height = max(1, width), max(1, height)
        self._H = None
        if self.cfg.calibration is not None:
            img = np.float32([(x * self.width, y * self.height) for x, y in self.cfg.calibration.image_points])
            H, _ = cv2.findHomography(img, np.float32(self.cfg.calibration.world_points), 0)
            self._H = H
        self._roi = None
        if self.cfg.roi and len(self.cfg.roi) >= 3:
            self._roi = np.float32([(x * self.width, y * self.height) for x, y in self.cfg.roi])
        self._line = None
        if self.cfg.line is not None:
            L = self.cfg.line
            a = np.array([L.p1[0] * self.width, L.p1[1] * self.height])
            b = np.array([L.p2[0] * self.width, L.p2[1] * self.height])
            ext = (b - a) * L.tolerance / max(np.linalg.norm(b - a) / max(self.width, self.height), 1e-6)
            self._line = (a - ext, b + ext, a, b)

    def resize(self, width: int, height: int) -> CameraGeometry:
        if (width, height) == (self.width, self.height):
            return self
        return CameraGeometry(self.cfg, width, height)

    @property
    def has_line(self) -> bool:
        return self._line is not None

    def anchor(self, box) -> Point:
        x1, y1, x2, y2 = box
        if self.cfg.anchor == "center":
            return ((x1 + x2) / 2, (y1 + y2) / 2)
        return ((x1 + x2) / 2, y2)

    def in_roi(self, pt: Point) -> bool:
        if self._roi is None:
            return True
        return cv2.pointPolygonTest(self._roi, (float(pt[0]), float(pt[1])), False) >= 0

    def to_world(self, pt: Point) -> Point | None:
        if self._H is None:
            return None
        v = self._H @ np.array([pt[0], pt[1], 1.0])
        if abs(v[2]) < 1e-12:
            return None
        return (float(v[0] / v[2]), float(v[1] / v[2]))

    def side(self, pt: Point) -> int:
        if self._line is None:
            return 0
        _, _, a, b = self._line
        c = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
        return 1 if c > 0 else (-1 if c < 0 else 0)

    def crossing(self, p_prev: Point, p_cur: Point) -> Crossing | None:
        """Segment p_prev->p_cur crosses the timing line in an allowed direction."""
        if self._line is None:
            return None
        a, b, _, _ = self._line
        p = np.asarray(p_prev, dtype=np.float64)
        r = np.asarray(p_cur, dtype=np.float64) - p
        s = b - a
        denom = r[0] * s[1] - r[1] * s[0]
        if abs(denom) < 1e-9:
            return None
        qp = a - p
        t = (qp[0] * s[1] - qp[1] * s[0]) / denom  # along movement
        u = (qp[0] * r[1] - qp[1] * r[0]) / denom  # along line
        if not (0.0 <= t <= 1.0 and 0.0 <= u <= 1.0):
            return None
        s_from, s_to = self.side(p_prev), self.side(p_cur)
        if s_from == s_to:
            return None
        direction = self.cfg.line.direction
        moved = s_to if s_to != 0 else -s_from
        if direction == "positive" and moved <= 0:
            return None
        if direction == "negative" and moved >= 0:
            return None
        return Crossing(alpha=float(t), side_from=s_from, side_to=s_to)

    def draw(self, img: np.ndarray) -> None:
        if self._line is not None:
            _, _, a, b = self._line
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 0, 255), 3, cv2.LINE_AA)
        if self._roi is not None:
            cv2.polylines(img, [self._roi.astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)


def polyline_length(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
