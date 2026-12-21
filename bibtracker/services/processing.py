"""Offline processing core (no database): photos and video files.

Used by both the CLI (standalone, fully offline) and the job worker (which
adds persistence through the callbacks).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ..config import PipelineConfig
from ..io.sources import iter_video, probe_video, read_image
from ..vision.annotate import draw_reads, draw_tracks
from ..vision.pipeline import CrossingEvent, Pipeline, TrackSummary
from .organizer import BibFolderWriter

log = logging.getLogger(__name__)

PipelineFactory = Callable[[], Pipeline]


class Cancelled(Exception):
    pass


@dataclass
class PhotoTagOut:
    bib: str | None
    confidence: float
    matched_start_list: bool
    box: list[float]
    raw_text: str


@dataclass
class PhotoOutcome:
    rel: str
    tags: list[PhotoTagOut] = field(default_factory=list)
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def bibs(self) -> list[str]:
        return [t.bib for t in self.tags if t.bib]


class _ThreadPipelines:
    """One pipeline per worker thread (pipelines are not thread-safe)."""

    def __init__(self, factory: PipelineFactory) -> None:
        self.factory = factory
        self.local = threading.local()

    def get(self) -> Pipeline:
        p = getattr(self.local, "p", None)
        if p is None:
            p = self.factory()
            self.local.p = p
        return p


def _process_one_photo(pipes: _ThreadPipelines, src: Path, rel: str, writer: BibFolderWriter | None,
                       cfg: PipelineConfig) -> PhotoOutcome:
    t0 = time.perf_counter()
    img = read_image(src)
    if img is None:
        return PhotoOutcome(rel, error="unreadable image")
    try:
        res = pipes.get().process_image(img)
    except Exception as exc:  # never let one bad photo kill a batch
        log.exception("failed on %s", rel)
        return PhotoOutcome(rel, error=f"processing error: {exc}")
    tags = [
        PhotoTagOut(r.text, round(r.weight, 4), r.matched_start_list, [round(v, 1) for v in r.box], r.raw_text)
        for r in res.reads if r.text
    ]
    tags.sort(key=lambda t: -t.confidence)
    if writer is not None:
        writer.add_photo(src, rel, [t.bib for t in tags])
        if cfg.output.save_crops:
            for i, r in enumerate(x for x in res.reads if x.text):
                H, W = img.shape[:2]
                x1, y1, x2, y2 = r.person_box or r.box
                crop = img[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
                if crop.size:
                    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, cfg.output.jpeg_quality])
                    if ok:
                        writer.add_crop(r.text, rel, i, buf.tobytes())
        if cfg.output.save_annotated:
            ok, buf = cv2.imencode(".jpg", draw_reads(img, res.reads, res.persons), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                from .organizer import unique_name, write_bytes_atomic

                write_bytes_atomic(writer.out / "annotated" / unique_name(rel), buf.tobytes())
    return PhotoOutcome(rel, tags, None, (time.perf_counter() - t0) * 1000)


def run_photos(
    files: Iterable[tuple[Path, str]],
    factory: PipelineFactory,
    cfg: PipelineConfig,
    writer: BibFolderWriter | None,
    on_result: Callable[[PhotoOutcome], None],
    should_stop: Callable[[], bool] = lambda: False,
    workers: int = 1,
) -> None:
    """Process photos with ``workers`` threads; ``on_result`` runs on the
    calling thread (safe for DB writes). Raises :class:`Cancelled`."""
    pipes = _ThreadPipelines(factory)
    files = iter(files)
    workers = max(1, workers)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="photo") as pool:
        pending = set()
        exhausted = False
        while True:
            while not exhausted and len(pending) < workers * 2:
                if should_stop():
                    break
                try:
                    src, rel = next(files)
                except StopIteration:
                    exhausted = True
                    break
                pending.add(pool.submit(_process_one_photo, pipes, src, rel, writer, cfg))
            if not pending:
                break
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for f in done:
                on_result(f.result())
            if should_stop():
                for f in pending:
                    f.cancel()
                raise Cancelled()


@dataclass
class VideoRunStats:
    frames: int = 0
    tracks: int = 0
    crossings: int = 0
    seconds: float = 0.0
    duration: float = 0.0


def run_video(
    src: Path,
    rel: str,
    pipeline: Pipeline,
    cfg: PipelineConfig,
    on_crossing: Callable[[CrossingEvent], None],
    on_track: Callable[[TrackSummary], None],
    on_progress: Callable[[float], None] = lambda f: None,
    should_stop: Callable[[], bool] = lambda: False,
    clock_start: float | None = None,
    annotated_path: Path | None = None,
) -> VideoRunStats:
    info = probe_video(src)
    stats = VideoRunStats(duration=info.duration)
    pipeline.reset()
    t0 = time.perf_counter()
    vw = None
    last_report = 0.0
    try:
        for frame, meta in iter_video(src, sample_fps=cfg.output.video_sample_fps, clock_start=clock_start):
            if should_stop():
                raise Cancelled()
            res = pipeline.process_frame(frame, meta)
            stats.frames += 1
            for c in res.crossings:
                stats.crossings += 1
                on_crossing(c)
            for t in res.finished:
                stats.tracks += 1
                on_track(t)
            if annotated_path is not None:
                if vw is None:
                    annotated_path.parent.mkdir(parents=True, exist_ok=True)
                    fps = min(info.fps, cfg.output.video_sample_fps)
                    vw = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
                vw.write(draw_tracks(frame, res.tracks, pipeline.geometry, f"{meta.pts:8.2f}s"))
            if info.duration > 0 and meta.pts - last_report >= 1.0:
                last_report = meta.pts
                on_progress(min(0.999, meta.pts / info.duration))
        crossings, summaries = pipeline.finish()
        for c in crossings:
            stats.crossings += 1
            on_crossing(c)
        for t in summaries:
            stats.tracks += 1
            on_track(t)
    finally:
        if vw is not None:
            vw.release()
    stats.seconds = time.perf_counter() - t0
    on_progress(1.0)
    return stats
