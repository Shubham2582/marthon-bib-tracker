"""Turn an image region (bib box, runner torso, or whole frame) into BibReads."""

from __future__ import annotations

import logging
from typing import Literal

import cv2
import numpy as np

from ..config import PipelineConfig
from .bibtext import BibRules, split_tokens
from .ocr import DigitReader, TextEngine
from .types import BibRead, BoxT, TextLine, clip_box

log = logging.getLogger(__name__)

RegionKind = Literal["bib", "torso", "frame"]

# Desired crop height (px) before OCR for each region kind
_TARGET_H = {"bib": 112, "torso": 360, "frame": 0}
_MAX_UPSCALE = 4.0


def sharpness(gray: np.ndarray) -> float:
    """Normalised focus measure in 0..1 (variance of Laplacian)."""
    if gray.size == 0:
        return 0.0
    v = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(1.0 - np.exp(-v / 300.0))


def enhance(img: np.ndarray) -> np.ndarray:
    """Contrast + sharpening for hard crops (shadow, glare, motion blur)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.6, blur, -0.6, 0)


class BibRecognizer:
    def __init__(
        self,
        cfg: PipelineConfig,
        rules: BibRules,
        text_engine: TextEngine | None,
        digit_reader: DigitReader | None,
    ) -> None:
        self.cfg = cfg
        self.rules = rules
        self.text = text_engine if "ocr" in cfg.recognition.engines else None
        self.digits = digit_reader if "digits" in cfg.recognition.engines else None
        if self.text is None and self.digits is None:
            raise RuntimeError("no recognition engine available (need OCR or digit model)")

    # ------------------------------------------------------------------
    def read_region(
        self,
        frame: np.ndarray,
        region: BoxT,
        kind: RegionKind,
        det_score: float = 1.0,
        person_box: BoxT | None = None,
    ) -> list[BibRead]:
        H, W = frame.shape[:2]
        pad = self.cfg.detection.bib_padding if kind == "bib" else 0.0
        x1, y1, x2, y2 = region
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        rx1, ry1, rx2, ry2 = clip_box((x1 - pw, y1 - ph, x2 + pw, y2 + ph), W, H)
        ix1, iy1, ix2, iy2 = int(rx1), int(ry1), int(np.ceil(rx2)), int(np.ceil(ry2))
        crop = frame[iy1:iy2, ix1:ix2]
        if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
            return []
        scale = 1.0
        target = _TARGET_H[kind]
        if target and crop.shape[0] < target:
            scale = min(_MAX_UPSCALE, target / crop.shape[0])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        reads = self._read_crop(crop, kind)
        if self.cfg.recognition.enhance_retry and kind != "frame":
            best = max((r[1] for r in reads), default=0.0)
            if best < self.cfg.recognition.min_ocr_score + 0.15:
                reads2 = self._read_crop(enhance(crop), kind)
                if max((r[1] for r in reads2), default=0.0) > best:
                    reads = reads2

        out: list[BibRead] = []
        for cand_text, score, raw, matched, lbox, line_h in reads:
            # map line box back to frame coordinates
            fx1 = ix1 + lbox[0] / scale
            fy1 = iy1 + lbox[1] / scale
            fx2 = ix1 + lbox[2] / scale
            fy2 = iy1 + lbox[3] / scale
            if kind == "bib":
                box = region
            else:  # grow the text box to approximate the printed bib
                gw, gh = (fx2 - fx1) * 0.25, (fy2 - fy1) * 0.6
                box = clip_box((fx1 - gw, fy1 - gh, fx2 + gw, fy2 + gh), W, H)
            text_h_px = line_h / scale
            q_size = float(np.clip((text_h_px - 8) / 32.0, 0.0, 1.0))
            g = cv2.cvtColor(frame[int(fy1):int(np.ceil(fy2)), int(fx1):int(np.ceil(fx2))], cv2.COLOR_BGR2GRAY) \
                if fy2 - fy1 >= 2 and fx2 - fx1 >= 2 else np.zeros((0, 0), np.uint8)
            quality = 0.6 * q_size + 0.4 * sharpness(g)
            ok = cand_text is not None and score >= self.cfg.recognition.min_ocr_score
            out.append(
                BibRead(
                    box=box,
                    det_score=det_score,
                    text=cand_text if ok else None,
                    ocr_score=score,
                    raw_text=raw,
                    matched_start_list=matched,
                    quality=quality,
                    person_box=person_box,
                    source=kind,
                )
            )
        if kind == "bib" and not out:
            out.append(BibRead(box=region, det_score=det_score, text=None, ocr_score=0.0, person_box=person_box, source=kind))
        if kind in ("bib", "torso"):
            # one runner wears one bib: keep the strongest valid read
            valid = [r for r in out if r.text]
            if valid:
                out = [max(valid, key=lambda r: r.ocr_score * (0.5 + 0.5 * r.quality))]
            elif kind == "torso":
                out = []
            else:
                out = out[:1]
        return out

    # ------------------------------------------------------------------
    def _read_crop(self, crop: np.ndarray, kind: RegionKind):
        """Returns [(bib|None, score, raw, matched, line_box, line_height)]."""
        lines: list[tuple[TextLine, str]] = []
        if self.text is not None:
            try:
                for ln in self.text.read(crop, max_lines=self.cfg.detection.max_text_regions):
                    lines.append((ln, "ocr"))
            except Exception:
                log.exception("text engine failed on crop %s", crop.shape)
        if self.digits is not None and kind == "bib":
            try:
                for ln in self.digits.read(crop):
                    lines.append((ln, "digits"))
            except Exception:
                log.exception("digit reader failed on crop %s", crop.shape)
        if not lines:
            return []
        max_h = max(ln.height for ln, _ in lines) or 1.0
        scored: dict[tuple, list] = {}
        results = []
        for ln, _engine in lines:
            size_prior = (ln.height / max_h) ** 0.5
            best = None
            for tok in split_tokens(ln.text):
                for cand in self.rules.candidates(tok)[:3]:
                    s = ln.score * cand.factor * size_prior
                    if best is None or s > best[1]:
                        best = (cand.text, s, ln.text, cand.matched_start_list)
            if best is None:
                results.append((None, ln.score * size_prior, ln.text, False, ln.box, ln.height))
                continue
            # inside one bib crop the same string from both engines is one bib;
            # elsewhere only fuse reads at (roughly) the same location
            key = (best[0],) if kind == "bib" else (best[0], _bucket(ln.box))
            if key in scored:
                # same string read by both engines at the same place: fuse evidence
                prev = scored[key]
                prev[1] = 1.0 - (1.0 - prev[1]) * (1.0 - best[1])
                continue
            entry = [best[0], best[1], best[2], best[3], ln.box, ln.height]
            scored[key] = entry
            results.append(entry)
        results = [tuple(r) for r in results]
        results.sort(key=lambda r: -r[1])
        return results


def _bucket(box: BoxT) -> tuple[int, int]:
    return int((box[0] + box[2]) / 2 // 24), int((box[1] + box[3]) / 2 // 24)
