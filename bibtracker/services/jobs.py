"""Durable job queue on the relational database.

* Claiming is a compare-and-set UPDATE, safe with many workers on PostgreSQL
  and with several threads on SQLite.
* A running job holds a lease that a heartbeat thread renews. If a worker
  dies, the lease expires and another worker re-queues the job (up to
  ``MAX_ATTEMPTS``), resuming photo batches where they stopped.
* Cancellation is cooperative via ``cancel_requested``.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path

from sqlalchemy import delete, select, update

from ..config import Settings
from ..db.models import Checkpoint, Event, Job, Passage, PhotoTag, TrackRecord
from ..db.session import session_scope
from ..io.sources import IMAGE_EXT, VIDEO_EXT, list_media
from .bus import bus
from .context import effective_config, event_overrides, load_base_config, make_pipeline, resolve_input, start_list
from .organizer import BibFolderWriter, safe_name, write_csv
from .processing import Cancelled, PhotoOutcome, run_photos, run_video
from .timing import NewPassage, compute_results, record_passage, results_csv

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
TERMINAL = ("completed", "failed", "cancelled")


def worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


def claim_next(owner: str, lease_seconds: int) -> int | None:
    now = time.time()
    with session_scope() as s:
        # recover expired leases first
        expired = s.execute(
            select(Job).where(Job.status == "running", Job.lease_expires < now)
        ).scalars().all()
        for j in expired:
            if j.attempts >= MAX_ATTEMPTS:
                j.status, j.error, j.finished_at = "failed", "worker lost repeatedly; giving up", now
            else:
                j.status, j.lease_owner, j.message = "queued", None, "re-queued after worker loss"
            log.warning("job %s lease expired -> %s", j.id, j.status)
        s.flush()
        cand = s.execute(
            select(Job.id).where(Job.status == "queued").order_by(Job.created_at, Job.id).limit(5)
        ).scalars().all()
        for jid in cand:
            res = s.execute(
                update(Job)
                .where(Job.id == jid, Job.status == "queued")
                .values(status="running", lease_owner=owner, lease_expires=now + lease_seconds,
                        attempts=Job.attempts + 1, started_at=now, error=None)
            )
            if res.rowcount == 1:
                return jid
    return None


class _Heartbeat(threading.Thread):
    def __init__(self, job_id: int, owner: str, lease: int) -> None:
        super().__init__(daemon=True, name=f"hb-{job_id}")
        self.job_id, self.owner, self.lease = job_id, owner, lease
        self.stop_evt = threading.Event()
        self.cancel = threading.Event()
        self.lost = threading.Event()

    def run(self) -> None:
        while not self.stop_evt.wait(max(2.0, self.lease / 4)):
            try:
                with session_scope() as s:
                    res = s.execute(
                        update(Job)
                        .where(Job.id == self.job_id, Job.lease_owner == self.owner, Job.status == "running")
                        .values(lease_expires=time.time() + self.lease)
                    )
                    if res.rowcount != 1:
                        self.lost.set()  # someone else owns it now: stop working
                        return
                    if s.execute(select(Job.cancel_requested).where(Job.id == self.job_id)).scalar():
                        self.cancel.set()
            except Exception:
                log.exception("heartbeat failed for job %s", self.job_id)


class JobRunner:
    def __init__(self, settings: Settings, owner: str | None = None) -> None:
        self.settings = settings
        self.owner = owner or worker_id()

    # ------------------------------------------------------------------
    def run(self, job_id: int) -> None:
        hb = _Heartbeat(job_id, self.owner, self.settings.job_lease_seconds)
        hb.start()
        should_stop = lambda: hb.cancel.is_set() or hb.lost.is_set()  # noqa: E731
        status, error = "completed", None
        try:
            self._execute(job_id, should_stop)
        except Cancelled:
            status = "cancelled" if hb.cancel.is_set() else "lost"
        except Exception as exc:
            log.exception("job %s failed", job_id)
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            error_tb = traceback.format_exc(limit=8)
            log.debug(error_tb)
        finally:
            hb.stop_evt.set()
        if status == "lost":
            log.warning("job %s lease lost; leaving it to the new owner", job_id)
            return
        with session_scope() as s:
            j = s.get(Job, job_id)
            if j is not None and j.lease_owner == self.owner:
                j.status, j.error, j.finished_at = status, error, time.time()
                j.lease_owner, j.lease_expires = None, None
                if status == "completed":
                    j.progress = 1.0
                    j.message = "done"
        bus.publish(f"job.{job_id}", {"id": job_id, "status": status, "error": error})

    # ------------------------------------------------------------------
    def _progress(self, job_id: int, processed: int, total: int, message: str, stats: dict | None = None,
                  fraction: float | None = None) -> None:
        prog = fraction if fraction is not None else (processed / total if total else 0.0)
        with session_scope() as s:
            vals = dict(processed=processed, total=total, progress=round(min(prog, 0.999), 4), message=message)
            if stats is not None:
                vals["stats"] = stats
            s.execute(update(Job).where(Job.id == job_id, Job.lease_owner == self.owner).values(**vals))
        bus.publish(f"job.{job_id}", {"id": job_id, "status": "running", "processed": processed,
                                      "total": total, "progress": prog, "message": message})

    def _execute(self, job_id: int, should_stop) -> None:
        st = self.settings
        with session_scope() as s:
            job = s.get(Job, job_id)
            if job is None:
                return
            inputs = list(job.inputs or [])
            options = dict(job.options or {})
            event_id, checkpoint_id = job.event_id, job.checkpoint_id
            gun_time = s.get(Event, event_id).gun_time if event_id else None
            cfg = effective_config(load_base_config(st), event_overrides(s, event_id), options.get("pipeline"))
            bibs = start_list(s, event_id)
            done_media = set(s.execute(select(PhotoTag.media).where(PhotoTag.job_id == job_id)).scalars())
            videos_done = set(job.stats.get("videos_done", [])) if job.stats else set()
            out_dir = Path(job.output_dir) if job.output_dir else st.outputs_dir / f"job_{job_id}"
            job.output_dir = str(out_dir)
            if checkpoint_id is not None and s.get(Checkpoint, checkpoint_id) is None:
                checkpoint_id = None

        # ---- expand inputs ------------------------------------------------
        photos: list[tuple[Path, str]] = []
        videos: list[tuple[Path, str]] = []
        for raw in inputs:
            root = resolve_input(st, raw)
            items = [(f, f.relative_to(root).as_posix()) for f in list_media(root)] if root.is_dir() \
                else [(root, root.name)]
            prefix = "" if len(inputs) == 1 else safe_name(Path(raw).name) + "/"
            for f, rel in items:
                ext = f.suffix.lower()
                if ext in IMAGE_EXT:
                    photos.append((f, prefix + rel))
                elif ext in VIDEO_EXT:
                    videos.append((f, prefix + rel))
        if not photos and not videos:
            raise ValueError("no supported photos or videos found in the inputs")

        writer = BibFolderWriter(out_dir, cfg.output.organize, cfg.output.unknown_folder)
        total = len(photos) + len(videos)
        processed = len(done_media) + len(videos_done)
        stats = {"photos": len(photos), "videos": len(videos), "videos_done": sorted(videos_done)}
        self._progress(job_id, processed, total, "starting", stats)
        factory = lambda: make_pipeline(st, cfg, bibs)  # noqa: E731

        # ---- photos -----------------------------------------------------------
        todo = [(f, r) for f, r in photos if r not in done_media]
        last = [0.0]
        counters = {"processed": processed}

        def on_result(o: PhotoOutcome) -> None:
            with session_scope() as s:
                if o.tags:
                    for t in o.tags:
                        s.add(PhotoTag(job_id=job_id, media=o.rel, bib=t.bib, confidence=t.confidence,
                                       matched_start_list=t.matched_start_list, box=t.box, raw_text=t.raw_text[:100]))
                else:
                    s.add(PhotoTag(job_id=job_id, media=o.rel, bib=None, confidence=0.0,
                                   raw_text=(o.error or "")[:100]))
            counters["processed"] += 1
            now = time.time()
            if now - last[0] > 1.0:
                last[0] = now
                self._progress(job_id, counters["processed"], total, f"photo {o.rel}")

        if todo:
            run_photos(todo, factory, cfg, writer, on_result, should_stop, workers=int(options.get("workers", 1)))

        # ---- videos -------------------------------------------------------------
        pending_videos = [(f, r) for f, r in videos if r not in videos_done]
        if pending_videos:
            pipeline = make_pipeline(st, cfg, bibs, options.get("geometry"))
            clock = options.get("clock_start")
            for f, rel in pending_videos:
                with session_scope() as s:  # wipe partial output of an interrupted attempt
                    s.execute(delete(Passage).where(Passage.job_id == job_id, Passage.media == rel))
                    s.execute(delete(TrackRecord).where(TrackRecord.job_id == job_id, TrackRecord.media == rel))
                vstem = safe_name(Path(rel).stem)
                clock_start = float(clock) if clock is not None else (gun_time if gun_time is not None else None)

                def on_track(t, rel=rel, vstem=vstem):
                    snap_rel = None
                    for k, (_, jpeg) in enumerate(t.snapshots):
                        p = writer.add_snapshot(t.bib, f"{vstem}_t{t.best_view_pts:09.2f}_trk{t.track_id}_{k}.jpg", jpeg)
                        snap_rel = snap_rel or str(p)
                    with session_scope() as s:
                        s.add(TrackRecord(
                            event_id=event_id, job_id=job_id, media=rel, track_key=t.track_id, bib=t.bib,
                            confidence=t.confidence, confirmed=t.confirmed, first_seen=t.first_wall,
                            last_seen=t.last_wall, first_pts=t.first_pts, last_pts=t.last_pts,
                            best_view=t.best_view_wall, crossing_time=t.crossing_wall, n_frames=t.n_frames,
                            n_reads=t.n_reads, speed_mps=t.speed_mps, candidates=t.candidates,
                            trajectory=t.trajectory, snapshot=snap_rel,
                        ))

                def on_crossing(c, rel=rel, vstem=vstem):
                    snap = None
                    if c.snapshot:
                        snap = str(writer.add_snapshot(c.bib, f"{vstem}_pass_t{c.pts:09.2f}_trk{c.track_id}.jpg", c.snapshot))
                    with session_scope() as s:
                        record_passage(s, NewPassage(
                            event_id=event_id, checkpoint_id=checkpoint_id, bib=c.bib, time=c.wall_time,
                            media_time=c.pts, confidence=c.confidence, confirmed=c.confirmed, job_id=job_id,
                            media=rel, mode=c.mode, position=list(c.position),
                            world=list(c.world) if c.world else None, snapshot=snap,
                        ), cfg.timing.dedupe_seconds, cfg.timing.min_lap_seconds)

                base = counters["processed"]
                vs = run_video(
                    f, rel, pipeline, cfg, on_crossing, on_track,
                    on_progress=lambda frac, base=base, rel=rel: self._progress(
                        job_id, base, total, f"video {rel} {frac*100:.0f}%", fraction=(base + frac) / total),
                    should_stop=should_stop, clock_start=clock_start,
                    annotated_path=(out_dir / "annotated" / f"{vstem}.mp4") if cfg.output.save_annotated else None,
                )
                counters["processed"] += 1
                videos_done.add(rel)
                stats["videos_done"] = sorted(videos_done)
                stats.setdefault("video_stats", {})[rel] = vs.__dict__
                self._progress(job_id, counters["processed"], total, f"video {rel} done", dict(stats))

        # ---- summaries ------------------------------------------------------------
        self._write_summaries(job_id, out_dir, event_id)
        with session_scope() as s:
            n_tags = s.execute(select(PhotoTag).where(PhotoTag.job_id == job_id, PhotoTag.bib.is_not(None))).scalars().all()
            stats["bibs"] = len({t.bib for t in n_tags})
            stats["tags"] = len(n_tags)
            stats["passages"] = len(s.execute(select(Passage.id).where(Passage.job_id == job_id)).all())
        self._progress(job_id, total, total, "writing summaries", stats)

    def _write_summaries(self, job_id: int, out_dir: Path, event_id: int | None) -> None:
        with session_scope() as s:
            tags = s.execute(select(PhotoTag).where(PhotoTag.job_id == job_id).order_by(PhotoTag.media)).scalars().all()
            if tags:
                write_csv(out_dir / "photos.csv", ["photo", "bib", "confidence", "in_start_list", "box", "raw_text"],
                          ([t.media, t.bib or "", t.confidence, t.matched_start_list, json.dumps(t.box), t.raw_text or ""]
                           for t in tags))
                per_bib: dict[str, list] = {}
                for t in tags:
                    if t.bib:
                        per_bib.setdefault(t.bib, []).append(t)
                write_csv(out_dir / "bibs.csv", ["bib", "photos", "best_confidence", "files"],
                          ([b, len(v), max(x.confidence for x in v), ";".join(sorted({x.media for x in v}))]
                           for b, v in sorted(per_bib.items())))
            passages = s.execute(select(Passage).where(Passage.job_id == job_id).order_by(Passage.time)).scalars().all()
            if passages:
                prim = [p for p in passages if p.status in ("auto", "verified", "corrected", "manual")]
                write_csv(out_dir / "passages.csv",
                          ["order", "bib", "time", "video", "video_time_s", "confidence", "confirmed", "status"],
                          ([i, p.bib or "", f"{p.time:.3f}", p.media or "", f"{(p.media_time or 0):.3f}",
                            p.confidence, p.confirmed, p.status] for i, p in enumerate(prim, 1)))
            tracks = s.execute(select(TrackRecord).where(TrackRecord.job_id == job_id)).scalars().all()
            if tracks:
                data = [{
                    "track": t.track_key, "video": t.media, "bib": t.bib, "confidence": t.confidence,
                    "confirmed": t.confirmed, "first_seen": t.first_seen, "last_seen": t.last_seen,
                    "first_video_s": t.first_pts, "last_video_s": t.last_pts, "crossing_time": t.crossing_time,
                    "speed_mps": t.speed_mps, "candidates": t.candidates, "trajectory": t.trajectory,
                } for t in tracks]
                tmp = out_dir / "tracks.json.part"
                tmp.write_text(json.dumps(data, indent=1))
                os.replace(tmp, out_dir / "tracks.json")
            if event_id is not None:
                try:
                    (out_dir / "results.csv").write_text(results_csv(compute_results(s, event_id)))
                except LookupError:
                    pass


class WorkerPool:
    """Background threads that pull and execute jobs."""

    def __init__(self, settings: Settings, concurrency: int = 1) -> None:
        self.settings = settings
        self.concurrency = concurrency
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        for i in range(self.concurrency):
            t = threading.Thread(target=self._loop, name=f"job-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout)

    def _loop(self) -> None:
        runner = JobRunner(self.settings)
        while not self._stop.is_set():
            try:
                jid = claim_next(runner.owner, self.settings.job_lease_seconds)
            except Exception:
                log.exception("job claim failed")
                jid = None
            if jid is None:
                self._stop.wait(1.0)
                continue
            log.info("worker %s running job %s", runner.owner, jid)
            runner.run(jid)
