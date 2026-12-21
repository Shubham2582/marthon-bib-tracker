"""Drawing helpers for previews and annotated outputs."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .geometry import CameraGeometry
from .types import BibRead, TrackSnapshot

_GREEN = (60, 200, 60)
_AMBER = (0, 180, 255)
_GREY = (160, 160, 160)


def _label(img, text, x, y, color):
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, img.shape[0] / 1400), max(1, img.shape[0] // 700)
    (tw, tht), base = cv2.getTextSize(text, font, scale, th)
    y = max(y, tht + 6)
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), font, scale, (0, 0, 0), th, cv2.LINE_AA)


def draw_reads(img: np.ndarray, reads: Iterable[BibRead], persons: Iterable = ()) -> np.ndarray:
    out = img.copy()
    for p in persons:
        cv2.rectangle(out, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), _GREY, 1)
    for r in reads:
        x1, y1, x2, y2 = (int(v) for v in r.box)
        color = _GREEN if r.text else _AMBER
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        _label(out, f"{r.text or '?'} {r.ocr_score:.2f}", x1, y1, color)
    return out


def draw_tracks(
    img: np.ndarray,
    tracks: Iterable[TrackSnapshot],
    geometry: CameraGeometry | None = None,
    hud: str | None = None,
) -> np.ndarray:
    out = img.copy()
    if geometry is not None:
        geometry.draw(out)
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t.box)
        color = _GREEN if t.bib_confirmed else (_AMBER if t.bib else _GREY)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{t.track_id} {t.bib or '...'}"
        if t.bib and not t.bib_confirmed:
            label += "?"
        _label(out, label, x1, y1, color)
        for r in t.reads:
            if r.text:
                bx1, by1, bx2, by2 = (int(v) for v in r.box)
                cv2.rectangle(out, (bx1, by1), (bx2, by2), (255, 255, 255), 1)
        ax, ay = int(t.anchor[0]), int(t.anchor[1])
        cv2.circle(out, (ax, ay), 4, color, -1)
    if hud:
        _label(out, hud, 8, 28, (240, 240, 240))
    return out
