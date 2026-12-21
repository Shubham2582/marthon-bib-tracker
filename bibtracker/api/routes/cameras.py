"""Cameras / live streams."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from ...db.models import Camera, Checkpoint, Event
from ...db.session import get_session
from ...io.sources import classify
from ...services.streams import snapshot_frame
from ..deps import not_found, row
from ..schemas import CameraIn, CameraPatch, ProbeIn

router = APIRouter(prefix="/api", tags=["cameras"])


def _cam_dict(request: Request, c: Camera) -> dict:
    d = row(c)
    d["runtime"] = request.app.state.streams.status(c.id)
    return d


def _check_refs(s: Session, event_id: int, checkpoint_id) -> None:
    if s.get(Event, event_id) is None:
        raise HTTPException(400, "event does not exist")
    if checkpoint_id is not None:
        cp = s.get(Checkpoint, checkpoint_id)
        if cp is None or cp.event_id != event_id:
            raise HTTPException(400, "checkpoint does not belong to the event")


def _check_uri(uri: str) -> None:
    try:
        kind = classify(uri)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if kind in ("image", "images"):
        raise HTTPException(400, "a camera source must be a stream URL, webcam index or video file")


@router.get("/cameras")
def list_cameras(request: Request, event_id: int | None = None, s: Session = Depends(get_session)):
    stmt = select(Camera).order_by(Camera.id)
    if event_id is not None:
        stmt = stmt.where(Camera.event_id == event_id)
    return [_cam_dict(request, c) for c in s.execute(stmt).scalars()]


@router.post("/cameras", status_code=201)
def create_camera(body: CameraIn, request: Request, s: Session = Depends(get_session)):
    _check_refs(s, body.event_id, body.checkpoint_id)
    _check_uri(body.source_uri)
    c = Camera(**body.model_dump())
    s.add(c)
    s.flush()
    return _cam_dict(request, c)


@router.get("/cameras/{cam_id}")
def get_camera(cam_id: int, request: Request, s: Session = Depends(get_session)):
    c = s.get(Camera, cam_id)
    if c is None:
        raise not_found("camera")
    d = _cam_dict(request, c)
    d["recent_passages"] = request.app.state.streams.recent_passages(cam_id)
    return d


@router.patch("/cameras/{cam_id}")
def update_camera(cam_id: int, body: CameraPatch, request: Request, s: Session = Depends(get_session)):
    c = s.get(Camera, cam_id)
    if c is None:
        raise not_found("camera")
    data = body.model_dump(exclude_unset=True)
    if "checkpoint_id" in data:
        _check_refs(s, c.event_id, data["checkpoint_id"])
    if "source_uri" in data:
        _check_uri(data["source_uri"])
    for k, v in data.items():
        setattr(c, k, v)
    s.flush()
    return _cam_dict(request, c)


@router.delete("/cameras/{cam_id}", status_code=204)
def delete_camera(cam_id: int, request: Request, s: Session = Depends(get_session)):
    c = s.get(Camera, cam_id)
    if c is None:
        raise not_found("camera")
    request.app.state.streams.stop(cam_id, wait=2.0)
    s.delete(c)


@router.post("/cameras/{cam_id}/start")
def start_camera(cam_id: int, request: Request, s: Session = Depends(get_session)):
    c = s.get(Camera, cam_id)
    if c is None:
        raise not_found("camera")
    if not c.enabled:
        raise HTTPException(409, "camera is disabled")
    return request.app.state.streams.start(cam_id)


@router.post("/cameras/{cam_id}/stop")
async def stop_camera(cam_id: int, request: Request):
    st = await run_in_threadpool(request.app.state.streams.stop, cam_id)
    return st or {"camera_id": cam_id, "state": "stopped"}


@router.post("/cameras/{cam_id}/restart")
async def restart_camera(cam_id: int, request: Request):
    return await run_in_threadpool(request.app.state.streams.restart, cam_id)


@router.get("/cameras/{cam_id}/snapshot.jpg")
async def camera_snapshot(cam_id: int, request: Request, s: Session = Depends(get_session)):
    """Latest annotated preview if running, else one raw frame from the source."""
    jpeg = request.app.state.streams.preview(cam_id)
    if jpeg is None:
        c = s.get(Camera, cam_id)
        if c is None:
            raise not_found("camera")
        jpeg = await run_in_threadpool(snapshot_frame, c.source_uri, 15.0)
    if jpeg is None:
        raise HTTPException(502, "could not read a frame from the source")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/cameras/{cam_id}/preview.mjpg")
async def camera_mjpeg(cam_id: int, request: Request):
    mgr = request.app.state.streams
    if mgr.status(cam_id) is None:
        raise HTTPException(409, "camera is not running")

    async def gen():
        last = None
        idle = 0
        while not await request.is_disconnected():
            jpeg = mgr.preview(cam_id)
            if jpeg is not None and jpeg is not last:
                last, idle = jpeg, 0
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            else:
                idle += 1
                if idle > 600:  # ~60 s without frames
                    break
            await asyncio.sleep(0.1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@router.post("/cameras/probe")
async def probe_source(body: ProbeIn):
    """Test a source URI before saving a camera: returns a frame."""
    _check_uri(body.uri)
    jpeg = await run_in_threadpool(snapshot_frame, body.uri, 15.0)
    if jpeg is None:
        raise HTTPException(502, "could not read a frame from the source")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
