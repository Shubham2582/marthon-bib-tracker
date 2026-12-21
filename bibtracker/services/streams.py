"""Live camera processing.

One :class:`StreamRunner` thread per running camera:

    LiveSource (reader thread, latest frame only, auto-reconnect)
        -> Pipeline.process_frame (throttled to camera.max_fps)
        -> passages (DB, de-duplicated) + bus events (WebSocket) + preview JPEG
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque

import cv2

from ..config import Settings
from ..db.models import Camera, Checkpoint, TrackRecord
from ..db.session import session_scope
from ..io.sources import LiveSource
from ..vision.annotate import draw_tracks
from .bus import bus
from .context import effective_config, event_overrides, load_base_config, make_pipeline, start_list
from .organizer import BibFolderWriter
from .timing import NewPassage, record_passage

log = logging.getLogger(__name__)

MAX_CONSECUTIVE_ERRORS = 50
PREVIEW_FPS = 8.0


class StreamRunner(threading.Thread):
    def __init__(self, settings: Settings, camera_id: int) -> None:
        super().__init__(daemon=True, name=f"cam-{camera_id}")
        self.settings = settings
        self.camera_id = camera_id
        self.session = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self._stop = threading.Event()
        self.state = "starting"
        self.error: str | None = None
        self.source: LiveSource | None = None
        self.started_at = time.time()
        self.frames = 0
        self.proc_ms = deque(maxlen=50)
        self.proc_times = deque(maxlen=50)
        self.passages = 0
        self.active_tracks = 0
        self.last_passages: deque = deque(maxlen=50)
        self._preview: bytes | None = None
        self._preview_lock = threading.Lock()
        self._preview_t = 0.0

    # ------------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        if self.source:
            self.source.stop()

    def preview(self) -> bytes | None:
        with self._preview_lock:
            return self._preview

    def status(self) -> dict:
        pt = list(self.proc_times)
        fps = (len(pt) - 1) / (pt[-1] - pt[0]) if len(pt) >= 2 and pt[-1] > pt[0] else 0.0
        return {
            "camera_id": self.camera_id,
            "session": self.session,
            "state": self.state,
            "error": self.error,
            "started_at": self.started_at,
            "frames_processed": self.frames,
            "processing_fps": round(fps, 2),
            "avg_latency_ms": round(sum(self.proc_ms) / len(self.proc_ms), 1) if self.proc_ms else None,
            "passages": self.passages,
            "active_tracks": self.active_tracks,
            "source": self.source.health.as_dict() if self.source else None,
        }

    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            log.exception("camera %s crashed", self.camera_id)
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            if self.source:
                self.source.stop()
            if self.state not in ("error", "ended"):
                self.state = "stopped"
            bus.publish(f"camera.{self.camera_id}", {"camera_id": self.camera_id, "status": self.status()})

    def _run(self) -> None:
        st = self.settings
        with session_scope() as s:
            cam = s.get(Camera, self.camera_id)
            if cam is None:
                raise LookupError("camera not found")
            event_id, checkpoint_id = cam.event_id, cam.checkpoint_id
            cp_name = s.get(Checkpoint, checkpoint_id).name if checkpoint_id else None
            cfg = effective_config(load_base_config(st), event_overrides(s, event_id), cam.pipeline)
            bibs = start_list(s, event_id)
            uri, max_fps, geometry = cam.source_uri, max(0.5, cam.max_fps or 10.0), dict(cam.geometry or {})
            clock_offset, record = cam.clock_offset or 0.0, cam.record_snapshots
        pipeline = make_pipeline(st, cfg, bibs, geometry or None)
        writer = BibFolderWriter(st.outputs_dir / "live" / f"camera_{self.camera_id}" / self.session,
                                 "copy", cfg.output.unknown_folder) if record else None
        self.source = LiveSource(uri).start()
        self.state = "connecting"
        seq = 0
        min_dt = 1.0 / max_fps
        last_proc = 0.0
        errors = 0
        while not self._stop.is_set():
            frame, meta, seq = self.source.read(seq, timeout=1.0)
            h = self.source.health
            if frame is None:
                if self.source.ended:
                    self.state = "ended" if h.state == "ended" else "error"
                    self.error = h.error
                    break
                self.state = h.state if h.state in ("connecting", "reconnecting") else self.state
                continue
            now = time.monotonic()
            if now - last_proc < min_dt:
                continue
            last_proc = now
            self.state = "live"
            meta.wall_time += clock_offset
            try:
                res = pipeline.process_frame(frame, meta)
                errors = 0
            except Exception as exc:
                errors += 1
                log.exception("camera %s frame error", self.camera_id)
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(f"too many consecutive processing errors: {exc}") from exc
                continue
            self.frames += 1
            self.proc_ms.append(res.elapsed_ms)
            self.proc_times.append(time.monotonic())
            self.active_tracks = len(res.tracks)
            for c in res.crossings:
                self._passage(c, event_id, checkpoint_id, cp_name, cfg, writer)
            for t in res.finished:
                self._track(t, event_id)
            if now - self._preview_t >= 1.0 / PREVIEW_FPS:
                self._preview_t = now
                img = draw_tracks(frame, res.tracks, pipeline.geometry,
                                  f"cam {self.camera_id}  {self.status()['processing_fps']:.1f} fps")
                if img.shape[1] > 1280:
                    sc = 1280 / img.shape[1]
                    img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self._preview_lock:
                        self._preview = buf.tobytes()
                bus.publish(f"camera.{self.camera_id}.tracks", {
                    "camera_id": self.camera_id,
                    "tracks": [{"id": t.track_id, "bib": t.bib, "confirmed": t.bib_confirmed,
                                "confidence": t.bib_confidence,
                                "x": round(t.anchor[0] / frame.shape[1], 4), "y": round(t.anchor[1] / frame.shape[0], 4),
                                "world": t.world} for t in res.tracks],
                })
        crossings, summaries = pipeline.finish()
        for c in crossings:
            self._passage(c, event_id, checkpoint_id, cp_name, cfg, writer)
        for t in summaries:
            self._track(t, event_id)

    def _passage(self, c, event_id, checkpoint_id, cp_name, cfg, writer) -> None:
        snap = None
        if writer is not None and c.snapshot:
            try:
                snap = str(writer.add_snapshot(c.bib, f"pass_{c.wall_time:.2f}_trk{c.track_id}.jpg", c.snapshot))
            except Exception:
                log.exception("snapshot write failed")
        with session_scope() as s:
            p = record_passage(s, NewPassage(
                event_id=event_id, checkpoint_id=checkpoint_id, camera_id=self.camera_id, bib=c.bib,
                time=c.wall_time, media_time=c.pts, confidence=c.confidence, confirmed=c.confirmed,
                mode=c.mode, position=list(c.position), world=list(c.world) if c.world else None, snapshot=snap,
            ), cfg.timing.dedupe_seconds, cfg.timing.min_lap_seconds)
            data = {"id": p.id, "event_id": event_id, "checkpoint_id": checkpoint_id, "checkpoint": cp_name,
                    "camera_id": self.camera_id, "bib": p.bib, "time": p.time, "confidence": p.confidence,
                    "confirmed": p.confirmed, "status": p.status}
        self.passages += 1
        self.last_passages.appendleft(data)
        bus.publish(f"event.{event_id}.passage", data)

    def _track(self, t, event_id) -> None:
        if t.bib is None and t.n_reads == 0 and t.crossing_wall is None:
            return  # spectators / noise: nothing worth storing
        with session_scope() as s:
            s.add(TrackRecord(
                event_id=event_id, camera_id=self.camera_id, session=self.session, track_key=t.track_id,
                bib=t.bib, confidence=t.confidence, confirmed=t.confirmed, first_seen=t.first_wall,
                last_seen=t.last_wall, first_pts=t.first_pts, last_pts=t.last_pts, best_view=t.best_view_wall,
                crossing_time=t.crossing_wall, n_frames=t.n_frames, n_reads=t.n_reads, speed_mps=t.speed_mps,
                candidates=t.candidates, trajectory=t.trajectory,
            ))


class StreamManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._runners: dict[int, StreamRunner] = {}
        self._lock = threading.Lock()

    def start(self, camera_id: int) -> dict:
        with self._lock:
            r = self._runners.get(camera_id)
            if r is not None and r.is_alive():
                return r.status()
            r = StreamRunner(self.settings, camera_id)
            self._runners[camera_id] = r
            r.start()
            return r.status()

    def stop(self, camera_id: int, wait: float = 5.0) -> dict | None:
        with self._lock:
            r = self._runners.get(camera_id)
        if r is None:
            return None
        r.stop()
        r.join(wait)
        return r.status()

    def restart(self, camera_id: int) -> dict:
        self.stop(camera_id)
        return self.start(camera_id)

    def status(self, camera_id: int) -> dict | None:
        r = self._runners.get(camera_id)
        return r.status() if r else None

    def recent_passages(self, camera_id: int) -> list[dict]:
        r = self._runners.get(camera_id)
        return list(r.last_passages) if r else []

    def preview(self, camera_id: int) -> bytes | None:
        r = self._runners.get(camera_id)
        return r.preview() if r else None

    def all_status(self) -> list[dict]:
        return [r.status() for r in list(self._runners.values())]

    def shutdown(self) -> None:
        for cid in list(self._runners):
            try:
                self.stop(cid, wait=3.0)
            except Exception:
                log.exception("stopping camera %s", cid)


def snapshot_frame(uri: str, timeout: float = 15.0) -> bytes | None:
    """Grab one JPEG from a source (for camera setup UI)."""
    src = LiveSource(uri, reconnect=False, open_timeout=min(timeout, 10.0)).start()
    try:
        frame, _, _ = src.read(0, timeout=timeout)
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None
    finally:
        src.stop()
