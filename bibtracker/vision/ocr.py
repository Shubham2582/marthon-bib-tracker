"""Text detection + recognition engines.

* :class:`TextEngine`   - PP-OCRv3 (DB text detector + angle classifier + CRNN
  recogniser) on ONNX Runtime via the ``rapidocr_onnxruntime`` package, whose
  wheel bundles the model files, so it works fully offline.
* :class:`DigitReader`  - the project's own YOLO digit detector, with
  multi-line clustering (two-row bibs, number under a name banner).

Instances are *not* thread-safe; the pipeline owns one per worker thread.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .types import BoxT, TextLine

log = logging.getLogger(__name__)


def _rapid_root() -> Path:
    import rapidocr_onnxruntime

    return Path(rapidocr_onnxruntime.__file__).resolve().parent


class TextEngine:
    def __init__(self, use_cuda: bool = False, det_limit_side: int = 960) -> None:
        root = _rapid_root()
        # rapidocr resolves its sub-modules from its own directory
        import sys

        if str(root) not in sys.path:
            sys.path.append(str(root))
        from rapidocr_onnxruntime.ch_ppocr_v3_det import TextDetector
        from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer

        det_cfg = {
            "use_cuda": use_cuda,
            "model_path": str(root / "models" / "ch_PP-OCRv3_det_infer.onnx"),
            "limit_side_len": det_limit_side,
            "limit_type": "max",
            "thresh": 0.3,
            "box_thresh": 0.5,
            "max_candidates": 1000,
            "unclip_ratio": 1.6,
            "use_dilation": True,
            "score_mode": "fast",
        }
        rec_cfg = {
            "use_cuda": use_cuda,
            "model_path": str(root / "models" / "ch_PP-OCRv3_rec_infer.onnx"),
            "rec_img_shape": [3, 48, 320],
            "rec_batch_num": 8,
        }
        self.det = TextDetector(det_cfg)
        self.rec = TextRecognizer(rec_cfg)

    # ------------------------------------------------------------------
    def detect(self, img: np.ndarray) -> list[np.ndarray]:
        """Text quadrilaterals (4x2 float32) in ``img`` coordinates."""
        if img is None or img.size == 0 or min(img.shape[:2]) < 8:
            return []
        boxes, _ = self.det(img)
        if boxes is None or len(boxes) == 0:
            return []
        return [np.asarray(b, dtype=np.float32) for b in boxes]

    def recognize(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Recognise text strips (assumed roughly upright).

        * Runners are upright, so the upright reading is preferred; the 180deg
          reading is used only when it is clearly better. (The stock angle
          classifier confidently flips heavy fonts, e.g. "77777" -> "LLLLL".)
        * Short or weak strings are verified by recognising the strip tiled
          twice: a CRNN is poorly calibrated on 1-3 characters, and reading
          the expected doubled string is strong evidence.
        """
        crops = [np.ascontiguousarray(c) for c in crops if c is not None and c.size and min(c.shape[:2]) >= 4]
        if not crops:
            return []
        up, _ = self.rec(list(crops))
        results = [(str(t), float(sc)) for t, sc in up]
        weak = [i for i, (t, sc) in enumerate(results) if sc < 0.8]
        if weak:
            flipped, _ = self.rec([np.ascontiguousarray(np.rot90(crops[i], 2)) for i in weak])
            for i, (t, sc) in zip(weak, flipped):
                if float(sc) > results[i][1] + 0.15 and t:
                    results[i] = (str(t), float(sc))
        verify = [i for i, (t, sc) in enumerate(results) if t and (len(_alnum(t)) <= 3 or sc < 0.65)]
        if verify:
            tiles = []
            for i in verify:
                c = crops[i]
                gap = np.full((c.shape[0], max(2, c.shape[0] // 2), 3), int(np.median(c)), np.uint8)
                tiles.append(np.hstack([c, gap, c]))
            tiled, _ = self.rec(tiles)
            for i, (t2, sc2) in zip(verify, tiled):
                t = _alnum(results[i][0])
                if t and _alnum(str(t2)) == t + t:
                    results[i] = (results[i][0], max(results[i][1], float(sc2)))
        return results

    def read(self, img: np.ndarray, max_lines: int = 40) -> list[TextLine]:
        """Detect + recognise all text lines in ``img``."""
        quads = self.detect(img)
        if not quads:
            return []
        # largest text first: bib numbers are the dominant text on a bib
        quads.sort(key=lambda q: -_quad_height(q))
        quads = quads[:max_lines]
        crops = [rectify(img, q) for q in quads]
        recs = self.recognize(crops)
        lines = []
        for q, (text, score) in zip(quads, recs):
            if not text:
                continue
            x1, y1 = float(q[:, 0].min()), float(q[:, 1].min())
            x2, y2 = float(q[:, 0].max()), float(q[:, 1].max())
            lines.append(TextLine(text=text, score=score, box=(x1, y1, x2, y2), height=_quad_height(q)))
        return lines


def _alnum(t: str) -> str:
    import unicodedata

    return "".join(ch for ch in unicodedata.normalize("NFKC", t).upper() if ch.isalnum())


def _quad_height(q: np.ndarray) -> float:
    return float(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))


def rectify(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-correct a text quadrilateral into a horizontal strip."""
    q = quad.astype(np.float32)
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    w, h = max(w, 2), max(h, 2)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(q, dst)
    out = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h / w >= 1.5:  # vertical text strip
        out = np.rot90(out)
    return np.ascontiguousarray(out)


# ----------------------------------------------------------------------
# YOLO digit reader
# ----------------------------------------------------------------------


class DigitReader:
    """Reads digits with a per-digit YOLO detector (classes '0'..'9')."""

    def __init__(self, detector, conf: float = 0.4, iou: float = 0.45) -> None:
        self.detector = detector
        self.conf = conf
        self.iou = iou
        names = getattr(detector, "names", {}) or {}
        # map class index -> digit character; default 0..9 identity
        self.class_to_char: dict[int, str] = {}
        for i in range(max(10, len(names))):
            n = str(names.get(i, i))
            if len(n) == 1 and n.isalnum():
                self.class_to_char[i] = n.upper()
            elif n.isdigit():
                self.class_to_char[i] = str(int(n) % 10)

    def read(self, crop: np.ndarray) -> list[TextLine]:
        dets = self.detector.detect(crop, self.conf, self.iou)
        items = []
        for d, c in dets:
            ch = self.class_to_char.get(c)
            if ch is None:
                continue
            items.append((d.box, d.score, ch))
        if not items:
            return []
        return [_line_from(group) for group in cluster_lines(items)]


def cluster_lines(items: list[tuple[BoxT, float, str]]) -> list[list[tuple[BoxT, float, str]]]:
    """Group character boxes into text lines by vertical overlap."""
    items = sorted(items, key=lambda it: (it[0][1] + it[0][3]) / 2)
    lines: list[list[tuple[BoxT, float, str]]] = []
    for it in items:
        cy = (it[0][1] + it[0][3]) / 2
        h = it[0][3] - it[0][1]
        placed = False
        for line in lines:
            ly1 = np.median([b[0][1] for b in line])
            ly2 = np.median([b[0][3] for b in line])
            lh = ly2 - ly1
            if ly1 - 0.25 * lh <= cy <= ly2 + 0.25 * lh and 0.5 < h / max(lh, 1e-6) < 2.0:
                line.append(it)
                placed = True
                break
        if not placed:
            lines.append([it])
    out = []
    for line in lines:
        line.sort(key=lambda it: it[0][0])
        # drop duplicate overlapping characters (keep higher score)
        dedup: list[tuple[BoxT, float, str]] = []
        for it in line:
            if dedup:
                prev = dedup[-1]
                ov = min(prev[0][2], it[0][2]) - max(prev[0][0], it[0][0])
                if ov > 0.6 * min(prev[0][2] - prev[0][0], it[0][2] - it[0][0]):
                    if it[1] > prev[1]:
                        dedup[-1] = it
                    continue
            dedup.append(it)
        out.append(dedup)
    return out


def _line_from(group: list[tuple[BoxT, float, str]]) -> TextLine:
    xs1 = min(b[0][0] for b in group)
    ys1 = min(b[0][1] for b in group)
    xs2 = max(b[0][2] for b in group)
    ys2 = max(b[0][3] for b in group)
    text = "".join(b[2] for b in group)
    # geometric mean penalises one weak digit more than arithmetic mean
    score = float(np.exp(np.mean(np.log(np.clip([b[1] for b in group], 1e-6, 1.0)))))
    # irregular spacing hints at a missed digit
    if len(group) >= 3:
        centers = [(b[0][0] + b[0][2]) / 2 for b in group]
        gaps = np.diff(centers)
        if gaps.max() > 1.8 * np.median(gaps):
            score *= 0.6
    return TextLine(text=text, score=score, box=(xs1, ys1, xs2, ys2), height=float(ys2 - ys1))


def try_text_engine(use_cuda: bool = False) -> TextEngine | None:
    try:
        return TextEngine(use_cuda=use_cuda)
    except Exception:
        log.exception("text OCR engine unavailable")
        return None
