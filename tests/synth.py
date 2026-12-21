"""Synthetic race imagery for tests: real people (bundled sample photos or
procedural figures) wearing rendered bibs, plus moving-camera video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FIXTURES = Path(__file__).parent / "fixtures"

# person boxes in fixtures/bus.jpg (from the COCO person detector)
BUS_PEOPLE = [(48, 398, 243, 905), (221, 403, 344, 859), (670, 393, 809, 880)]


def render_bib(text: str, w: int, h: int, color=(255, 255, 255), ink=(0, 0, 0), banner: str | None = None) -> np.ndarray:
    bib = np.full((h, w, 3), color, np.uint8)
    cv2.rectangle(bib, (0, 0), (w - 1, h - 1), (90, 90, 90), max(1, h // 40))
    top = 0
    if banner:
        bh = h // 4
        cv2.rectangle(bib, (0, 0), (w, bh), (40, 40, 200), -1)
        cv2.putText(bib, banner, (int(w * 0.08), int(bh * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, bh / 40, (255, 255, 255), max(1, bh // 14))
        top = bh
    avail = h - top
    scale = 1.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    scale = min((w * 0.86) / tw, (avail * 0.62) / th)
    thick = max(2, int(scale * 2.2))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    cv2.putText(bib, text, ((w - tw) // 2, top + (avail + th) // 2), cv2.FONT_HERSHEY_DUPLEX, scale, ink, thick, cv2.LINE_AA)
    return bib


def put_bib(img: np.ndarray, person: tuple, text: str, **kw) -> tuple:
    x1, y1, x2, y2 = person
    pw, ph = x2 - x1, y2 - y1
    bw, bh = int(pw * 0.62), int(ph * 0.17)
    bx, by = x1 + (pw - bw) // 2, y1 + int(ph * 0.33)
    img[by:by + bh, bx:bx + bw] = render_bib(text, bw, bh, **kw)
    return (bx, by, bx + bw, by + bh)


def bus_with_bibs(bibs=("1234", "507", "A2045")) -> np.ndarray:
    img = cv2.imread(str(FIXTURES / "bus.jpg"))
    assert img is not None, "fixtures/bus.jpg missing"
    for p, b in zip(BUS_PEOPLE, bibs):
        put_bib(img, p, b)
    return img


def panning_video(path: Path, bibs=("1234", "507", "A2045"), n: int = 60, fps: float = 20.0, size=(640, 480)) -> Path:
    """Camera pans across a widened bus scene, so the runners move
    left->right through the whole frame (and across a centre line)."""
    scene = bus_with_bibs(bibs)[300:960]  # rows containing the people
    h, w = scene.shape[:2]
    pad = int(w * 0.9)
    bg = cv2.GaussianBlur(scene, (0, 0), 25)
    left = cv2.resize(bg[:, :40], (pad, h))
    right = cv2.resize(bg[:, -40:], (pad, h))
    wide = np.hstack([left, scene, right])
    out_w, out_h = size
    crop_w = int(h * out_w / out_h)
    max_x = wide.shape[1] - crop_w
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    for i in range(n):
        x0 = int(max_x * (1 - i / (n - 1)))
        frame = wide[:, x0:x0 + crop_w]
        vw.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
    vw.release()
    return path
