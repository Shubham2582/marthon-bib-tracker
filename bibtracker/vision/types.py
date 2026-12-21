"""Core value types shared by the vision pipeline.

Coordinates are always absolute pixel coordinates in the *original* frame,
boxes are ``(x1, y1, x2, y2)`` floats with x2 > x1 and y2 > y1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BoxT = tuple[float, float, float, float]


def clip_box(box: BoxT, width: int, height: int) -> BoxT:
    x1, y1, x2, y2 = box
    x1 = min(max(0.0, x1), width - 1.0)
    x2 = min(max(0.0, x2), float(width))
    y1 = min(max(0.0, y1), height - 1.0)
    y2 = min(max(0.0, y2), float(height))
    return (x1, y1, max(x2, x1 + 1.0), max(y2, y1 + 1.0))


def box_area(box: BoxT) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(a: BoxT, b: BoxT) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_containment(inner: BoxT, outer: BoxT) -> float:
    """Fraction of ``inner`` covered by ``outer``."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a = box_area(inner)
    return inter / a if a > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised IoU between (N,4) and (M,4) xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a[:, None, :]
    b = b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


@dataclass(slots=True)
class Detection:
    box: BoxT
    score: float
    label: str = "object"


@dataclass(slots=True)
class TextLine:
    """One OCR'd text line inside a crop (box in crop or frame coordinates)."""

    text: str
    score: float
    box: BoxT
    height: float


@dataclass(slots=True)
class BibRead:
    """A single-frame recognition of a bib.

    ``text`` is the normalised candidate (may be None when the region looked
    like a bib but no valid number could be read).
    """

    box: BoxT
    det_score: float
    text: str | None
    ocr_score: float
    raw_text: str = ""
    matched_start_list: bool = False
    quality: float = 0.0  # 0..1 image quality estimate (size, sharpness)
    person_box: BoxT | None = None
    source: str = "ocr"

    @property
    def weight(self) -> float:
        """Evidence weight of this read for temporal voting."""
        if not self.text:
            return 0.0
        w = self.ocr_score * (0.5 + 0.5 * self.det_score) * (0.4 + 0.6 * self.quality)
        if self.matched_start_list:
            w *= 1.25
        return float(w)


@dataclass(slots=True)
class FrameMeta:
    index: int
    pts: float  # seconds since source start (media time)
    wall_time: float  # unix epoch seconds (UTC) of this frame
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class TrackSnapshot:
    """Per-frame view of a tracked subject, returned by the pipeline."""

    track_id: int
    box: BoxT
    score: float
    bib: str | None
    bib_confidence: float
    bib_confirmed: bool
    reads: list[BibRead] = field(default_factory=list)
    anchor: tuple[float, float] = (0.0, 0.0)  # ground-contact point (bottom-centre)
    world: tuple[float, float] | None = None
