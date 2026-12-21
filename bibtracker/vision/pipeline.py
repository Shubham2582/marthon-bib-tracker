"""The recognition pipeline: frames in, identified + timed runners out.

Region strategy (``detection.strategy``), chosen automatically by default
from the models that are installed:

``bib_model``   YOLO bib detector finds bibs; persons (if a person model is
                installed) are used for tracking and bibs are attached to the
                person that contains them.
``person_text`` person detector + text detection inside the torso window.
                Works for any bib design without a trained bib model.
``text``        text detection on the full frame (no person model; also the
                photo fallback when no person is visible, e.g. close-ups).

A Pipeline instance is NOT thread-safe; create one per worker thread.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from ..config import PipelineConfig
from .bibtext import BibRules, StartList
from .geometry import CameraGeometry, CameraGeometryConfig
from .ocr import DigitReader, TextEngine, try_text_engine
from .recognize import BibRecognizer
from .tracker import ByteTracker, Track
from .types import BibRead, BoxT, FrameMeta, TrackSnapshot, box_area, box_containment, clip_box
from .voting import BibConsensus
from .yolo import Detector, load_detector

log = logging.getLogger(__name__)

PERSON_CLASS = 0  # COCO


# ----------------------------------------------------------------------
# Shared model cache (ONNX sessions are thread-safe for inference)
# ----------------------------------------------------------------------

_MODEL_CACHE: dict[tuple, Detector | None] = {}
_MODEL_LOCK = Lock()


def _resolve(models_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    p = Path(name)
    return p if p.is_absolute() else Path(models_dir) / p


def get_detector(models_dir: Path, name: str | None, size: int, providers: list[str], threads: int):
    path = _resolve(models_dir, name)
    if path is None:
        return None
    key = (str(path), size, tuple(providers), threads)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = load_detector(path, size, providers, threads)
        return _MODEL_CACHE[key]


def _cuda_available() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:  # pragma: no cover
        return False


def clear_model_cache() -> None:
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def model_status(cfg: PipelineConfig, models_dir: Path) -> dict:
    out = {}
    for key in ("bib_detector", "digit_detector", "person_detector"):
        p = _resolve(models_dir, getattr(cfg.models, key))
        found = None
        if p is not None:
            for c in (p, p.with_suffix(".onnx"), p.with_suffix(".pt")):
                if c.is_file():
                    found = c
                    break
        out[key] = {"configured": str(p) if p else None, "available": found is not None, "path": str(found) if found else None}
    try:
        import rapidocr_onnxruntime  # noqa: F401

        out["text_ocr"] = {"available": True, "engine": "PP-OCRv3 (onnxruntime)"}
    except Exception:
        out["text_ocr"] = {"available": False}
    return out


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


@dataclass
class ImageResult:
    reads: list[BibRead]
    persons: list[BoxT]
    strategy: str
    elapsed_ms: float

    @property
    def bibs(self) -> list[str]:
        seen, out = set(), []
        for r in sorted(self.reads, key=lambda r: -r.weight):
            if r.text and r.text not in seen:
                seen.add(r.text)
                out.append(r.text)
        return out


@dataclass
class CrossingEvent:
    track_id: int
    bib: str | None
    confidence: float
    confirmed: bool
    wall_time: float
    pts: float
    frame_index: int
    position: tuple[float, float]
    world: tuple[float, float] | None
    snapshot: bytes | None  # JPEG of the runner at the best read
    mode: str


@dataclass
class TrackSummary:
    track_id: int
    bib: str | None
    confidence: float
    confirmed: bool
    first_wall: float
    last_wall: float
    first_pts: float
    last_pts: float
    best_view_wall: float
    best_view_pts: float
    crossing_wall: float | None
    crossing_pts: float | None
    n_frames: int
    n_reads: int
    candidates: list[dict]
    trajectory: list[dict]
    speed_mps: float | None
    snapshots: list[tuple[float, bytes]]  # (weight, jpeg) best first


@dataclass
class FrameResult:
    meta: FrameMeta
    tracks: list[TrackSnapshot]
    crossings: list[CrossingEvent]
    finished: list[TrackSummary]
    elapsed_ms: float


@dataclass
class _TrackState:
    consensus: BibConsensus
    trajectory: deque = field(default_factory=lambda: deque(maxlen=900))
    n_frames: int = 0
    first_wall: float = 0.0
    first_pts: float = 0.0
    last_wall: float = 0.0
    last_pts: float = 0.0
    best_view_area: float = 0.0
    best_view_wall: float = 0.0
    best_view_pts: float = 0.0
    last_ocr_wall: float = -1e9
    crossing: tuple[float, float, int, tuple, tuple | None] | None = None  # wall, pts, idx, pos, world
    crossing_emitted: bool = False
    snapshots: list = field(default_factory=list)  # [(weight, jpeg)]
    last_anchor: tuple[float, float] | None = None


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------


class Pipeline:
    def __init__(
        self,
        cfg: PipelineConfig,
        models_dir: Path,
        start_list: list[str] | None = None,
        geometry: CameraGeometryConfig | None = None,
        text_engine: TextEngine | None = None,
    ) -> None:
        self.cfg = cfg
        m = cfg.models
        d = cfg.detection
        use_cuda = "CUDAExecutionProvider" in m.providers and _cuda_available()
        self.person_det = get_detector(models_dir, m.person_detector, d.person_input_size, m.providers, m.intra_op_threads)
        self.bib_det = get_detector(models_dir, m.bib_detector, d.bib_input_size, m.providers, m.intra_op_threads)
        digit_det = (
            get_detector(models_dir, m.digit_detector, cfg.recognition.digit_input_size, m.providers, m.intra_op_threads)
            if "digits" in cfg.recognition.engines
            else None
        )
        self.digit_reader = DigitReader(digit_det, conf=cfg.recognition.digit_conf) if digit_det else None
        self.text_engine = text_engine
        if self.text_engine is None and "ocr" in cfg.recognition.engines:
            self.text_engine = try_text_engine(use_cuda=use_cuda)

        self.strategy = self._choose_strategy()
        self.rules = BibRules(cfg.bib, StartList(start_list or []))
        self.recognizer = BibRecognizer(cfg, self.rules, self.text_engine, self.digit_reader)
        self.geometry_cfg = geometry
        self.geometry: CameraGeometry | None = None
        self.tracker = ByteTracker(cfg.tracking)
        self.states: dict[int, _TrackState] = {}
        self._pending_text_reads: dict[BoxT, BibRead] = {}
        self._bib_last: dict[str, dict] = {}
        log.info(
            "pipeline ready: strategy=%s person=%s bib=%s digits=%s ocr=%s start_list=%d",
            self.strategy, bool(self.person_det), bool(self.bib_det), bool(self.digit_reader),
            bool(self.text_engine), len(start_list or []),
        )

    def _choose_strategy(self) -> str:
        s = self.cfg.detection.strategy
        if s == "bib_model" and self.bib_det is None:
            raise RuntimeError("strategy 'bib_model' requested but no bib detector model is installed")
        if s == "person_text" and (self.person_det is None or self.text_engine is None):
            raise RuntimeError("strategy 'person_text' needs the person detector and the OCR engine")
        if s == "text" and self.text_engine is None:
            raise RuntimeError("strategy 'text' needs the OCR engine")
        if s != "auto":
            return s
        if self.bib_det is not None:
            return "bib_model"
        if self.person_det is not None and self.text_engine is not None:
            return "person_text"
        if self.text_engine is not None:
            return "text"
        raise RuntimeError("no usable detection strategy: install a bib/person model or the OCR engine")

    # ------------------------------------------------------------------
    # detection helpers
    # ------------------------------------------------------------------
    def _persons(self, frame: np.ndarray) -> list[tuple[BoxT, float]]:
        if self.person_det is None:
            return []
        d = self.cfg.detection
        dets = self.person_det.detect(frame, d.person_conf, d.person_iou, classes=[PERSON_CLASS])
        return [(x.box, x.score) for x, _ in dets if (x.box[3] - x.box[1]) >= d.min_person_height]

    def _bibs(self, frame: np.ndarray) -> list[tuple[BoxT, float]]:
        if self.bib_det is None:
            return []
        d = self.cfg.detection
        dets = self.bib_det.detect(frame, d.bib_conf, d.bib_iou)
        return [(x.box, x.score) for x, _ in dets if (x.box[3] - x.box[1]) >= d.min_bib_height]

    def _torso(self, pbox: BoxT, W: int, H: int) -> BoxT:
        d = self.cfg.detection
        x1, y1, x2, y2 = pbox
        h, w = y2 - y1, x2 - x1
        return clip_box((x1 - 0.05 * w, y1 + d.torso_top * h, x2 + 0.05 * w, y1 + d.torso_bottom * h), W, H)

    @staticmethod
    def _owner(bib: BoxT, persons: list[tuple[BoxT, float]]) -> int | None:
        best, best_i = 0.0, None
        for i, (p, _) in enumerate(persons):
            c = box_containment(bib, p)
            if c > best or (c == best and best_i is not None and box_area(p) < box_area(persons[best_i][0])):
                best, best_i = c, i
        return best_i if best >= 0.6 else None

    # ------------------------------------------------------------------
    # Photo mode (stateless)
    # ------------------------------------------------------------------
    def process_image(self, image: np.ndarray) -> ImageResult:
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("expected a BGR image")
        t0 = time.perf_counter()
        H, W = image.shape[:2]
        persons = self._persons(image)
        reads: list[BibRead] = []
        if self.strategy == "bib_model":
            for b, s in self._bibs(image):
                oi = self._owner(b, persons)
                reads += self.recognizer.read_region(image, b, "bib", s, persons[oi][0] if oi is not None else None)
        if self.strategy in ("person_text", "bib_model") and self.text_engine is not None:
            # torso OCR for runners without a (readable) detected bib
            covered = [r.person_box for r in reads if r.text and r.person_box is not None]
            for p, s in persons:
                if any(c == p for c in covered):
                    continue
                reads += self.recognizer.read_region(image, self._torso(p, W, H), "torso", s, p)
        if (self.strategy == "text" or (self.cfg.detection.full_frame_text_fallback and not any(r.text for r in reads))) \
                and self.text_engine is not None:
            reads += self.recognizer.read_region(image, (0, 0, W, H), "frame", 1.0, None)
        reads = self._dedupe_reads(reads)
        return ImageResult(reads=reads, persons=[p for p, _ in persons], strategy=self.strategy,
                           elapsed_ms=(time.perf_counter() - t0) * 1000)

    @staticmethod
    def _dedupe_reads(reads: list[BibRead]) -> list[BibRead]:
        best: dict[str, BibRead] = {}
        rest = []
        for r in reads:
            if not r.text:
                rest.append(r)
                continue
            if r.text not in best or r.weight > best[r.text].weight:
                best[r.text] = r
        return list(best.values()) + rest

    # ------------------------------------------------------------------
    # Video / stream mode (stateful)
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.tracker.reset()
        self.states.clear()
        self._bib_last.clear()

    def process_frame(self, frame: np.ndarray, meta: FrameMeta) -> FrameResult:
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        if self.geometry is None:
            self.geometry = CameraGeometry(self.geometry_cfg, W, H)
        else:
            self.geometry = self.geometry.resize(W, H)
        geo = self.geometry

        self._pending_text_reads.clear()
        persons = self._persons(frame)
        bibs = self._bibs(frame) if self.strategy == "bib_model" else []

        # --- subjects to track --------------------------------------------
        # subject = (box, score, [bib regions as (box, score)], kind)
        subjects: list[tuple[BoxT, float, list[tuple[BoxT, float]]]] = []
        if persons:
            subjects = [(p, s, []) for p, s in persons]
            for b, s in bibs:
                oi = self._owner(b, persons)
                if oi is not None:
                    subjects[oi][2].append((b, s))
                else:  # bib without visible person (occluded body): track bib itself
                    subjects.append((b, s, [(b, s)]))
        elif bibs:
            subjects = [(b, s, [(b, s)]) for b, s in bibs]
        elif self.strategy == "text" or (self.person_det is None and self.text_engine is not None):
            # no detector at all: text regions are the subjects
            for r in self.recognizer.read_region(frame, (0, 0, W, H), "frame"):
                if r.text:
                    subjects.append((r.box, max(0.6, r.ocr_score), [(r.box, -1.0)]))
                    self._pending_text_reads[r.box] = r

        subjects = [s for s in subjects if geo.in_roi(geo.anchor(s[0]))]

        active, removed = self.tracker.update([s[0] for s in subjects], [s[1] for s in subjects], meta.wall_time)

        # --- recognition budget: unconfirmed & big first --------------------
        order = sorted(
            active,
            key=lambda td: (
                self._state(td[0], meta).consensus.confirmed,
                -box_area(subjects[td[1]][0]),
            ),
        )
        budget = self.cfg.recognition.max_reads_per_frame
        snapshots: list[TrackSnapshot] = []
        crossings: list[CrossingEvent] = []
        for track, di in order:
            st = self._state(track, meta)
            sbox, sscore, sbibs = subjects[di]
            st.n_frames += 1
            st.last_wall, st.last_pts = meta.wall_time, meta.pts
            area = box_area(sbox)
            if area > st.best_view_area:
                st.best_view_area, st.best_view_wall, st.best_view_pts = area, meta.wall_time, meta.pts

            # recognition (re-verify confirmed tracks at most once per second)
            reads: list[BibRead] = []
            need = not st.consensus.confirmed or (meta.wall_time - st.last_ocr_wall) >= 1.0
            if need and budget > 0:
                reads = self._recognize_subject(frame, sbox, sscore, sbibs, persons_present=bool(persons))
                budget -= 1
                st.last_ocr_wall = meta.wall_time
                for r in reads:
                    st.consensus.add(r)
                    if r.text:
                        self._maybe_snapshot(st, frame, sbox, r.weight)

            # trajectory + line crossing
            anchor = geo.anchor(sbox)
            world = geo.to_world(anchor)
            st.trajectory.append({"t": round(meta.wall_time, 3), "pts": round(meta.pts, 3),
                                  "x": round(anchor[0] / W, 4), "y": round(anchor[1] / H, 4),
                                  "wx": round(world[0], 3) if world else None,
                                  "wy": round(world[1], 3) if world else None})
            if st.last_anchor is not None and st.crossing is None and geo.has_line:
                c = geo.crossing(st.last_anchor, anchor)
                if c is not None:
                    prev = st.trajectory[-2] if len(st.trajectory) >= 2 else st.trajectory[-1]
                    tw = prev["t"] + (meta.wall_time - prev["t"]) * c.alpha
                    tp = prev["pts"] + (meta.pts - prev["pts"]) * c.alpha
                    st.crossing = (tw, tp, meta.index, (anchor[0] / W, anchor[1] / H), world)
            st.last_anchor = anchor

            bib, conf, confirmed = st.consensus.result()
            if confirmed and bib and geo.has_line:
                self._stitch_crossing(track.track_id, st, bib, anchor, world, meta, W, H)
            if (
                self.cfg.timing.crossing_mode == "line"
                and st.crossing is not None
                and not st.crossing_emitted
                and confirmed
            ):
                crossings.append(self._crossing_event(track.track_id, st, bib, conf, confirmed))
                st.crossing_emitted = True
            snapshots.append(TrackSnapshot(track.track_id, sbox, sscore, bib, conf, confirmed, reads, anchor, world))

        finished = [self._finish(t, crossings) for t in removed]
        return FrameResult(meta, snapshots, crossings, finished, (time.perf_counter() - t0) * 1000)

    def _stitch_crossing(self, track_id: int, st: _TrackState, bib: str, anchor, world, meta: FrameMeta,
                         W: int, H: int) -> None:
        """Infer a crossing that happened while the runner was not tracked.

        Occlusion in a pack or dropped stream frames can split one runner into
        two tracks, one ending before the line and one starting after it -
        neither crosses on its own. If the same confirmed bib was last seen in
        another track on the other side of the line (within ``stitch_seconds``)
        the straight path between the two sightings is tested against the line
        and the crossing time interpolated along it.
        """
        geo = self.geometry
        prev = self._bib_last.get(bib)
        if (
            prev is not None
            and prev["track"] != track_id
            and st.crossing is None
            and not prev["crossed"]
            and 0 < meta.wall_time - prev["wall"] <= self.cfg.tracking.stitch_seconds
        ):
            c = geo.crossing(prev["anchor"], anchor)
            if c is not None:
                tw = prev["wall"] + (meta.wall_time - prev["wall"]) * c.alpha
                tp = prev["pts"] + (meta.pts - prev["pts"]) * c.alpha
                st.crossing = (tw, tp, meta.index, (anchor[0] / W, anchor[1] / H), world)
                old = self.states.get(prev["track"])
                if old is not None:  # the earlier track must not report it again
                    old.crossing_emitted = True
        self._bib_last[bib] = {"track": track_id, "wall": meta.wall_time, "pts": meta.pts, "anchor": anchor,
                               "crossed": st.crossing is not None}
        if len(self._bib_last) > 2000:  # bound memory on long streams
            horizon = meta.wall_time - 4 * max(self.cfg.tracking.stitch_seconds, 1.0)
            self._bib_last = {k: v for k, v in self._bib_last.items() if v["wall"] >= horizon}

    def finish(self) -> tuple[list[CrossingEvent], list[TrackSummary]]:
        """Flush all live tracks (end of file / stream stop)."""
        crossings: list[CrossingEvent] = []
        summaries = [self._finish(t, crossings) for t in self.tracker.flush()]
        self.states.clear()
        return crossings, summaries

    # ------------------------------------------------------------------
    def _recognize_subject(self, frame, sbox, sscore, sbibs, persons_present: bool) -> list[BibRead]:
        H, W = frame.shape[:2]
        reads: list[BibRead] = []
        for b, s in sbibs:
            if s < 0:  # text-strategy subject: already recognised
                r = self._pending_text_reads.pop(b, None)
                if r is not None:
                    reads.append(r)
                continue
            reads += self.recognizer.read_region(frame, b, "bib", s, sbox if persons_present else None)
        if not any(r.text for r in reads) and persons_present and self.text_engine is not None and not (
            sbibs and sbibs[0][0] == sbox
        ):
            reads += self.recognizer.read_region(frame, self._torso(sbox, W, H), "torso", sscore, sbox)
        return reads

    def _state(self, track: Track, meta: FrameMeta) -> _TrackState:
        st = self.states.get(track.track_id)
        if st is None:
            st = _TrackState(BibConsensus(self.cfg.voting))
            st.first_wall, st.first_pts = meta.wall_time, meta.pts
            self.states[track.track_id] = st
        return st

    def _maybe_snapshot(self, st: _TrackState, frame: np.ndarray, box: BoxT, weight: float) -> None:
        k = self.cfg.output.video_snapshot_per_bib
        if len(st.snapshots) >= k and weight <= st.snapshots[-1][0]:
            return
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        mw, mh = (x2 - x1) * 0.15, (y2 - y1) * 0.08
        x1, y1, x2, y2 = clip_box((x1 - mw, y1 - mh, x2 + mw, y2 + mh), W, H)
        crop = frame[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0:
            return
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.output.jpeg_quality])
        if not ok:
            return
        st.snapshots.append((weight, buf.tobytes()))
        st.snapshots.sort(key=lambda x: -x[0])
        del st.snapshots[k:]

    def _crossing_event(self, track_id: int, st: _TrackState, bib, conf, confirmed) -> CrossingEvent:
        mode = self.cfg.timing.crossing_mode
        if mode == "line" and st.crossing is not None:
            tw, tp, idx, pos, world = st.crossing
        elif mode == "best_view":
            tw, tp, idx, pos, world = st.best_view_wall, st.best_view_pts, -1, (0.0, 0.0), None
        elif mode == "last_seen":
            tw, tp, idx, pos, world = st.last_wall, st.last_pts, -1, (0.0, 0.0), None
        else:  # first_seen
            tw, tp, idx, pos, world = st.first_wall, st.first_pts, -1, (0.0, 0.0), None
        snap = st.snapshots[0][1] if st.snapshots else None
        return CrossingEvent(track_id, bib, conf, confirmed, tw, tp, idx, pos, world, snap, mode)

    def _finish(self, track: Track, crossings_out: list[CrossingEvent]) -> TrackSummary:
        st = self.states.pop(track.track_id, None) or _TrackState(BibConsensus(self.cfg.voting))
        bib, conf, confirmed = st.consensus.result()
        mode = self.cfg.timing.crossing_mode
        crossed = st.crossing is not None
        if not st.crossing_emitted:
            # line mode: every crossing is a timing event, even with an unreadable
            # bib (operators reconcile those); unconfirmed guesses are flagged.
            # other modes: only runners we could identify at all.
            if (mode == "line" and crossed) or (mode != "line" and bib is not None):
                crossings_out.append(self._crossing_event(track.track_id, st, bib, conf, confirmed))
                st.crossing_emitted = True
        traj = list(st.trajectory)
        if len(traj) > 120:  # keep it compact for storage
            step = len(traj) / 120
            traj = [traj[int(i * step)] for i in range(120)] + [traj[-1]]
        speed = None
        w = [(p["t"], p["wx"], p["wy"]) for p in st.trajectory if p["wx"] is not None]
        if len(w) >= 2 and w[-1][0] - w[0][0] > 0.3:
            dist = float(np.sum(np.hypot(np.diff([p[1] for p in w]), np.diff([p[2] for p in w]))))
            speed = round(dist / (w[-1][0] - w[0][0]), 3)
        return TrackSummary(
            track_id=track.track_id, bib=bib, confidence=conf, confirmed=confirmed,
            first_wall=st.first_wall, last_wall=st.last_wall, first_pts=st.first_pts, last_pts=st.last_pts,
            best_view_wall=st.best_view_wall, best_view_pts=st.best_view_pts,
            crossing_wall=st.crossing[0] if st.crossing else None,
            crossing_pts=st.crossing[1] if st.crossing else None,
            n_frames=st.n_frames, n_reads=st.consensus.n_reads, candidates=st.consensus.top(),
            trajectory=traj, speed_mps=speed, snapshots=list(st.snapshots),
        )
