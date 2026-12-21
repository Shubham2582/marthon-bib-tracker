"""Frame sources: video files, image folders, live streams and webcams.

Live sources run a dedicated reader thread that always holds only the most
recent frame (with its capture wall-clock time). Processing never builds a
backlog, so a slow CPU drops frames instead of drifting minutes behind a live
race. Connection loss is handled with exponential-backoff reconnects.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..vision.types import FrameMeta

log = logging.getLogger(__name__)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".m2ts", ".ts", ".webm", ".wmv", ".flv", ".mpg", ".mpeg"}
_STREAM_RE = re.compile(r"^(rtsp|rtsps|rtmp|rtmps|srt|udp|tcp|http|https)://", re.I)

# robust defaults for network streams through FFmpeg
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000|max_delay;500000")


def classify(uri: str) -> str:
    """'webcam' | 'stream' | 'video' | 'images' | 'image'."""
    u = str(uri).strip()
    if re.fullmatch(r"\d{1,2}", u):
        return "webcam"
    if _STREAM_RE.match(u):
        return "stream"
    p = Path(u)
    if p.is_dir():
        return "images"
    ext = p.suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    raise ValueError(f"unsupported source: {uri}")


def list_images(folder: Path, recursive: bool = True) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."))


def list_media(folder: Path, recursive: bool = True) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(
        p for p in it
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (IMAGE_EXT | VIDEO_EXT)
    )


def read_image(path: Path) -> np.ndarray | None:
    """Read an image honouring EXIF orientation; None if unreadable."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)  # unicode-safe on Windows
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # applies EXIF orientation
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    return img


@dataclass
class VideoInfo:
    fps: float
    frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frames / self.fps if self.fps > 0 and self.frames > 0 else 0.0


def probe_video(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (0 < fps < 1000):
            fps = 25.0
        return VideoInfo(fps, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                         int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def iter_video(
    path: Path,
    sample_fps: float | None = None,
    clock_start: float | None = None,
    start_offset: float = 0.0,
) -> Iterator[tuple[np.ndarray, FrameMeta]]:
    """Yield frames of a video file with media + wall timestamps.

    ``sample_fps`` limits processing rate (frames in between are skipped with
    ``grab()`` which avoids decoding cost). ``clock_start`` is the wall-clock
    time of the first frame; without it wall time == media time.
    """
    info = probe_video(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    try:
        step = 1.0 / sample_fps if sample_fps and sample_fps < info.fps else 0.0
        if start_offset > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_offset * 1000)
        next_t = -1.0
        idx = -1
        consecutive_fail = 0
        while True:
            if not cap.grab():
                # tolerate a few corrupt packets before calling it the end
                consecutive_fail += 1
                if consecutive_fail > 25 or (info.frames and idx >= info.frames - 2):
                    break
                continue
            consecutive_fail = 0
            idx += 1
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            pts = pos / 1000.0 if pos and pos > 0 else idx / info.fps
            if step and next_t >= 0 and pts < next_t - 1e-6:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if step:
                # keep a regular cadence; resync after gaps (corrupt segments)
                next_t = pts + step if next_t < 0 or next_t + step < pts else next_t + step
            wall = (clock_start + pts) if clock_start is not None else pts
            yield frame, FrameMeta(idx, pts, wall, frame.shape[1], frame.shape[0])
    finally:
        cap.release()


# ----------------------------------------------------------------------
# Live sources
# ----------------------------------------------------------------------


@dataclass
class SourceHealth:
    state: str = "idle"  # idle|connecting|live|reconnecting|ended|error|stopped
    error: str | None = None
    frames_read: int = 0
    reconnects: int = 0
    read_fps: float = 0.0
    width: int = 0
    height: int = 0
    last_frame_wall: float | None = None
    _t: list = field(default_factory=list, repr=False)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class LiveSource:
    """Threaded latest-frame reader with reconnect.

    ``uri`` may be a stream URL, a webcam index, or a video file (replayed in
    real time - useful for rehearsals and testing camera configuration).
    """

    def __init__(
        self,
        uri: str,
        reconnect: bool = True,
        max_backoff: float = 5.0,  # finish-line cameras must come back fast
        loop_file: bool = False,
        open_timeout: float = 10.0,
    ) -> None:
        self.uri = str(uri)
        self.kind = classify(self.uri)
        if self.kind in ("images", "image"):
            raise ValueError("live source must be a stream, webcam or video file")
        self.reconnect = reconnect
        self.max_backoff = max_backoff
        self.loop_file = loop_file
        self.open_timeout = open_timeout
        self.health = SourceHealth()
        self._lock = threading.Condition()
        self._frame: np.ndarray | None = None
        self._meta: FrameMeta | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.monotonic()

    # -- lifecycle ------------------------------------------------------
    def start(self) -> LiveSource:
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"src:{self.uri[:40]}", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        if self._thread:
            self._thread.join(timeout)
        self.health.state = "stopped"

    @property
    def ended(self) -> bool:
        return self.health.state in ("ended", "error", "stopped") and not (self._thread and self._thread.is_alive())

    # -- consumer API ---------------------------------------------------
    def read(self, last_seq: int, timeout: float = 1.0) -> tuple[np.ndarray | None, FrameMeta | None, int]:
        """Wait for a frame newer than ``last_seq``. Returns (frame, meta, seq)."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._seq <= last_seq and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.ended:
                    return None, None, last_seq
                self._lock.wait(remaining)
            return self._frame, self._meta, self._seq

    # -- reader thread ----------------------------------------------------
    def _open(self) -> cv2.VideoCapture:
        if self.kind == "webcam":
            cap = cv2.VideoCapture(int(self.uri))
        else:
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.open_timeout * 1000),
                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.open_timeout * 1000)]
            try:
                cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG, params)
            except Exception:
                cap = cv2.VideoCapture(self.uri)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _run(self) -> None:
        backoff = 1.0
        idx = 0
        is_file = self.kind == "video"
        while not self._stop.is_set():
            self.health.state = "connecting" if self.health.reconnects == 0 else "reconnecting"
            cap = self._open()
            if not cap.isOpened():
                cap.release()
                self.health.error = "could not open source"
                if not self.reconnect:
                    self.health.state = "error"
                    break
                self.health.reconnects += 1
                log.warning("source %s unavailable, retrying in %.0fs", self.uri, backoff)
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, self.max_backoff)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if not (0 < fps < 1000):
                fps = 25.0
            self.health.error = None
            self.health.state = "live"
            backoff = 1.0
            file_t0 = time.monotonic()
            file_pts0 = None
            fails = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if is_file or fails > 10:
                        break
                    time.sleep(0.02)
                    continue
                fails = 0
                now = time.time()
                if is_file:  # pace a file like a live camera
                    pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if file_pts0 is None:
                        file_pts0 = pos
                    wait = (pos - file_pts0) - (time.monotonic() - file_t0)
                    if wait > 0 and self._stop.wait(wait):
                        break
                    now = time.time()
                meta = FrameMeta(idx, time.monotonic() - self._t0, now, frame.shape[1], frame.shape[0])
                idx += 1
                h = self.health
                h.frames_read += 1
                h.width, h.height = frame.shape[1], frame.shape[0]
                h.last_frame_wall = now
                h._t.append(now)
                if len(h._t) > 30:
                    h._t.pop(0)
                if len(h._t) >= 2 and h._t[-1] > h._t[0]:
                    h.read_fps = round((len(h._t) - 1) / (h._t[-1] - h._t[0]), 2)
                with self._lock:
                    self._frame, self._meta = frame, meta
                    self._seq += 1
                    self._lock.notify_all()
            cap.release()
            if self._stop.is_set():
                break
            if is_file and not self.loop_file:
                self.health.state = "ended"
                break
            if not self.reconnect:
                self.health.state = "ended"
                break
            self.health.reconnects += 1
            self.health.state = "reconnecting"
            log.warning("source %s dropped, reconnecting in %.0fs", self.uri, backoff)
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, self.max_backoff)
        if self.health.state not in ("ended", "error"):
            self.health.state = "stopped"
        with self._lock:
            self._lock.notify_all()
