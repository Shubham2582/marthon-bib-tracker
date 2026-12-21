"""Uploads, offline jobs, job results, and single-image recognition."""

from __future__ import annotations

import base64
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from ...db.models import Checkpoint, Event, Job, Passage, PhotoTag, TrackRecord
from ...db.session import get_session
from ...io.sources import IMAGE_EXT, VIDEO_EXT
from ...services.context import (
    InputPathError,
    effective_config,
    event_overrides,
    make_pipeline,
    resolve_input,
    start_list,
)
from ...services.organizer import safe_name, unique_name
from ...vision.annotate import draw_reads
from ...vision.bibtext import normalize
from ..deps import file_url, not_found, row, settings_of
from ..schemas import JobIn

router = APIRouter(prefix="/api", tags=["jobs"])

CHUNK = 1024 * 1024
ALLOWED_UPLOAD = IMAGE_EXT | VIDEO_EXT | {".zip"}


def _job_dict(j: Job) -> dict:
    d = row(j)
    d.pop("lease_owner", None)
    return d


# ---------------------------------------------------------------- uploads
@router.post("/uploads", status_code=201)
async def upload(request: Request, files: list[UploadFile] = File(...)):
    """Upload photos/videos (or zip archives of them) into a new batch folder.
    Returns the batch path to use as a job input."""
    st = settings_of(request)
    batch = f"batch_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    dest = st.uploads_dir / batch
    dest.mkdir(parents=True, exist_ok=True)
    limit = st.max_upload_mb * 1024 * 1024
    total, saved, rejected = 0, 0, []
    try:
        for f in files:
            name = Path(f.filename or "file").name
            ext = Path(name).suffix.lower()
            if ext not in ALLOWED_UPLOAD:
                rejected.append(name)
                continue
            target = dest / safe_name(name)
            n = 1
            while target.exists():
                target = dest / f"{Path(safe_name(name)).stem}_{n}{ext}"
                n += 1
            tmp = target.with_name(target.name + ".part")
            # disk I/O off the event loop: live streams/websockets stay responsive
            out = await run_in_threadpool(open, tmp, "wb")
            try:
                while chunk := await f.read(CHUNK):
                    total += len(chunk)
                    if total > limit:
                        raise HTTPException(413, f"upload exceeds {st.max_upload_mb} MB")
                    await run_in_threadpool(out.write, chunk)
            finally:
                await run_in_threadpool(out.close)
            os.replace(tmp, target)
            if ext == ".zip":
                saved += await run_in_threadpool(_safe_extract, target, dest)
                target.unlink(missing_ok=True)
            else:
                saved += 1
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    if saved == 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise HTTPException(400, "no supported photo or video files in upload")
    return {"batch": batch, "path": str(dest), "files": saved, "rejected": rejected, "bytes": total}


def _safe_extract(archive: Path, dest: Path, max_files: int = 200_000, max_bytes: int = 200 * 1024**3) -> int:
    """Extract only media files, refusing path traversal and zip bombs."""
    n, size = 0, 0
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            ext = Path(info.filename).suffix.lower()
            if ext not in (IMAGE_EXT | VIDEO_EXT):
                continue
            parts = [safe_name(p) for p in Path(info.filename).parts if p not in ("", ".", "..")]
            if not parts or any(p.startswith("__MACOSX") for p in parts):
                continue
            target = (dest / Path(*parts)).resolve()
            if root not in target.parents:
                continue
            n += 1
            size += info.file_size
            if n > max_files or size > max_bytes:
                raise HTTPException(413, "archive too large")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
    return n


@router.get("/inbox")
def list_inbox(request: Request):
    """Folders/files available on the server for processing (inbox + allowed roots)."""
    st = settings_of(request)
    out = []
    for root in st.input_roots():
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_dir() or p.suffix.lower() in (IMAGE_EXT | VIDEO_EXT):
                out.append({"path": str(p), "name": p.name, "is_dir": p.is_dir(), "root": str(root)})
    return out


# ---------------------------------------------------------------- jobs
@router.post("/jobs", status_code=201)
def create_job(body: JobIn, request: Request, s: Session = Depends(get_session)):
    st = settings_of(request)
    if body.event_id is not None and s.get(Event, body.event_id) is None:
        raise HTTPException(400, "event does not exist")
    if body.checkpoint_id is not None:
        cp = s.get(Checkpoint, body.checkpoint_id)
        if cp is None or (body.event_id is not None and cp.event_id != body.event_id):
            raise HTTPException(400, "checkpoint does not belong to the event")
    inputs = []
    for raw in body.inputs:
        cand = raw
        if not os.path.isabs(raw) and (st.uploads_dir / raw).exists():
            cand = str(st.uploads_dir / raw)
        try:
            inputs.append(str(resolve_input(st, cand)))
        except InputPathError as e:
            raise HTTPException(400, str(e))
    kinds = set()
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            kinds.add("mixed")
        elif p.suffix.lower() in VIDEO_EXT:
            kinds.add("video")
        elif p.suffix.lower() in IMAGE_EXT:
            kinds.add("photos")
        else:
            raise HTTPException(400, f"unsupported input: {p.name}")
    options = {"pipeline": body.pipeline, "geometry": body.geometry, "workers": body.workers}
    if body.clock_start is not None:
        options["clock_start"] = body.clock_start
    j = Job(name=body.name or Path(inputs[0]).name, event_id=body.event_id, checkpoint_id=body.checkpoint_id,
            kind=kinds.pop() if len(kinds) == 1 else "mixed", inputs=inputs, options=options)
    s.add(j)
    s.flush()
    j.output_dir = str(st.outputs_dir / f"job_{j.id}")
    return _job_dict(j)


@router.get("/jobs")
def list_jobs(event_id: int | None = None, limit: int = Query(100, le=1000), s: Session = Depends(get_session)):
    stmt = select(Job).order_by(Job.created_at.desc()).limit(limit)
    if event_id is not None:
        stmt = stmt.where(Job.event_id == event_id)
    return [_job_dict(j) for j in s.execute(stmt).scalars()]


@router.get("/jobs/{job_id}")
def get_job(job_id: int, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None:
        raise not_found("job")
    return _job_dict(j)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None:
        raise not_found("job")
    if j.status == "queued":
        j.status, j.finished_at = "cancelled", time.time()
    elif j.status == "running":
        j.cancel_requested = True
    return _job_dict(j)


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: int, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None:
        raise not_found("job")
    if j.status not in ("failed", "cancelled", "completed"):
        raise HTTPException(409, "job is still active")
    j.status, j.error, j.cancel_requested, j.attempts = "queued", None, False, 0
    j.finished_at, j.message = None, "re-queued"
    return _job_dict(j)


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: int, request: Request, purge_output: bool = False, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None:
        raise not_found("job")
    if j.status == "running":
        raise HTTPException(409, "cancel the job first")
    out = j.output_dir
    s.execute(delete(PhotoTag).where(PhotoTag.job_id == job_id))
    s.execute(delete(Passage).where(Passage.job_id == job_id))
    s.execute(delete(TrackRecord).where(TrackRecord.job_id == job_id))
    s.delete(j)
    if purge_output and out:
        st = settings_of(request)
        p = Path(out).resolve()
        if st.outputs_dir.resolve() in p.parents:
            shutil.rmtree(p, ignore_errors=True)


@router.get("/jobs/{job_id}/bibs")
def job_bibs(job_id: int, q: str | None = None, s: Session = Depends(get_session)):
    """Bib -> number of photos/sightings, for the job's gallery."""
    if s.get(Job, job_id) is None:
        raise not_found("job")
    stmt = (select(PhotoTag.bib, func.count(func.distinct(PhotoTag.media)), func.max(PhotoTag.confidence))
            .where(PhotoTag.job_id == job_id).group_by(PhotoTag.bib))
    rows = s.execute(stmt).all()
    out = [{"bib": b, "photos": n, "best_confidence": round(c or 0, 3)} for b, n, c in rows]
    tr = s.execute(select(TrackRecord.bib, func.count(), func.max(TrackRecord.confidence))
                   .where(TrackRecord.job_id == job_id).group_by(TrackRecord.bib)).all()
    for b, n, c in tr:
        out.append({"bib": b, "tracks": n, "best_confidence": round(c or 0, 3)})
    if q:
        nq = normalize(q)
        out = [o for o in out if o["bib"] and nq in o["bib"]]
    out.sort(key=lambda o: (o["bib"] is None, o["bib"] or ""))
    return out


@router.get("/jobs/{job_id}/photos")
def job_photos(job_id: int, request: Request, bib: str | None = None, unidentified: bool = False,
               limit: int = Query(200, le=2000), offset: int = 0, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None:
        raise not_found("job")
    st = settings_of(request)
    stmt = select(PhotoTag).where(PhotoTag.job_id == job_id)
    if bib:
        stmt = stmt.where(PhotoTag.bib == normalize(bib))
    elif unidentified:
        stmt = stmt.where(PhotoTag.bib.is_(None))
    tags = s.execute(stmt.order_by(PhotoTag.media).offset(offset).limit(limit)).scalars().all()
    out_dir = Path(j.output_dir or "")
    res = []
    for t in tags:
        folder = t.bib or "_unidentified"
        p = out_dir / "bibs" / folder / unique_name(t.media)
        res.append({**row(t), "url": file_url(st, str(p)) if p.exists() else None})
    return res


@router.get("/jobs/{job_id}/tracks")
def job_tracks(job_id: int, request: Request, s: Session = Depends(get_session)):
    if s.get(Job, job_id) is None:
        raise not_found("job")
    st = settings_of(request)
    tr = s.execute(select(TrackRecord).where(TrackRecord.job_id == job_id).order_by(TrackRecord.first_seen)).scalars()
    return [{**row(t), "snapshot_url": file_url(st, t.snapshot)} for t in tr]


@router.get("/jobs/{job_id}/passages")
def job_passages(job_id: int, request: Request, s: Session = Depends(get_session)):
    if s.get(Job, job_id) is None:
        raise not_found("job")
    st = settings_of(request)
    ps = s.execute(select(Passage).where(Passage.job_id == job_id).order_by(Passage.time)).scalars()
    return [{**row(p), "snapshot_url": file_url(st, p.snapshot)} for p in ps]


@router.get("/jobs/{job_id}/download")
def download_job(job_id: int, request: Request, s: Session = Depends(get_session)):
    j = s.get(Job, job_id)
    if j is None or not j.output_dir:
        raise not_found("job")
    out = Path(j.output_dir)
    if not out.is_dir():
        raise HTTPException(404, "no output yet")
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=settings_of(request).data_dir)
    os.close(fd)

    def build():
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:  # jpgs don't compress
            for p in sorted(out.rglob("*")):
                if p.is_file() and not p.name.endswith(".part"):
                    z.write(p, p.relative_to(out).as_posix())

    build()
    return FileResponse(tmp, media_type="application/zip", filename=f"job_{job_id}_results.zip",
                        background=BackgroundTask(lambda: os.unlink(tmp)))


# ---------------------------------------------------------------- single image
@router.post("/recognize")
async def recognize(
    request: Request,
    file: UploadFile = File(...),
    event_id: int | None = None,
    s: Session = Depends(get_session),
):
    """Recognise bibs in one image (for quick tests and tuning)."""
    data = await file.read(50 * 1024 * 1024 + 1)
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(413, "image too large")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not a decodable image")
    st = settings_of(request)
    cfg = effective_config(request.app.state.base_config, event_overrides(s, event_id))
    bibs = start_list(s, event_id)

    key = (event_id, cfg.model_dump_json(), len(bibs), hash(tuple(bibs)))
    cache = request.app.state.pipelines

    def work():
        pipe, lock = cache.get(key, lambda: make_pipeline(st, cfg, bibs))
        with lock:  # a pipeline is single-threaded
            r = pipe.process_image(img)
        vis = draw_reads(img, r.reads, r.persons)
        if vis.shape[1] > 1600:
            sc = 1600 / vis.shape[1]
            vis = cv2.resize(vis, None, fx=sc, fy=sc)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return r, base64.b64encode(buf.tobytes()).decode() if ok else None

    try:
        r, b64 = await run_in_threadpool(work)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    return {
        "strategy": r.strategy,
        "elapsed_ms": round(r.elapsed_ms, 1),
        "bibs": r.bibs,
        "reads": [{"bib": x.text, "raw": x.raw_text, "ocr_score": round(x.ocr_score, 3), "quality": round(x.quality, 3),
                   "confidence": round(x.weight, 3), "in_start_list": x.matched_start_list,
                   "box": [round(v, 1) for v in x.box], "source": x.source} for x in r.reads],
        "persons": len(r.persons),
        "annotated_jpeg_base64": b64,
    }
