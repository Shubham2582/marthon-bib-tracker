"""Events, participants (start list), checkpoints, passages and results."""

from __future__ import annotations

import csv
import io
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from ...db.models import Camera, Checkpoint, Event, Participant, Passage
from ...db.session import get_session
from ...services.bus import bus
from ...services.timing import NewPassage, compute_results, record_passage, results_csv
from ...vision.bibtext import normalize
from ..deps import file_url, not_found, row, settings_of
from ..schemas import CheckpointIn, EventIn, EventPatch, ParticipantIn, PassageIn, PassagePatch

router = APIRouter(prefix="/api", tags=["events"])

MAX_START_LIST_BYTES = 20 * 1024 * 1024


def _event(s: Session, event_id: int) -> Event:
    ev = s.get(Event, event_id)
    if ev is None:
        raise not_found("event")
    return ev


def _event_dict(s: Session, ev: Event) -> dict:
    d = row(ev)
    d["participants"] = s.execute(select(func.count()).where(Participant.event_id == ev.id)).scalar_one()
    d["checkpoints"] = [row(c) for c in ev.checkpoints]
    d["cameras"] = s.execute(select(func.count()).where(Camera.event_id == ev.id)).scalar_one()
    d["passages"] = s.execute(select(func.count()).where(Passage.event_id == ev.id)).scalar_one()
    return d


# ---------------------------------------------------------------- events
@router.get("/events")
def list_events(s: Session = Depends(get_session)):
    evs = s.execute(select(Event).order_by(Event.created_at.desc())).scalars().all()
    return [_event_dict(s, e) for e in evs]


@router.post("/events", status_code=201)
def create_event(body: EventIn, s: Session = Depends(get_session)):
    ev = Event(**body.model_dump())
    s.add(ev)
    s.flush()
    s.add(Checkpoint(event_id=ev.id, name="Finish", order=100, is_finish=True))
    s.flush()
    s.refresh(ev)
    return _event_dict(s, ev)


@router.get("/events/{event_id}")
def get_event(event_id: int, s: Session = Depends(get_session)):
    return _event_dict(s, _event(s, event_id))


@router.patch("/events/{event_id}")
def update_event(event_id: int, body: EventPatch, s: Session = Depends(get_session)):
    ev = _event(s, event_id)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(ev, k, v)
    s.flush()
    return _event_dict(s, ev)


@router.post("/events/{event_id}/start-gun")
def fire_gun(event_id: int, s: Session = Depends(get_session)):
    """Set the gun time to *now* (server clock)."""
    ev = _event(s, event_id)
    ev.gun_time = time.time()
    bus.publish(f"event.{event_id}.gun", {"event_id": event_id, "gun_time": ev.gun_time})
    return _event_dict(s, ev)


@router.delete("/events/{event_id}", status_code=204)
def delete_event(event_id: int, request: Request, s: Session = Depends(get_session)):
    ev = _event(s, event_id)
    for cam in ev.cameras:
        request.app.state.streams.stop(cam.id, wait=2.0)
    s.delete(ev)


# ---------------------------------------------------------------- checkpoints
@router.post("/events/{event_id}/checkpoints", status_code=201)
def add_checkpoint(event_id: int, body: CheckpointIn, s: Session = Depends(get_session)):
    _event(s, event_id)
    if body.is_finish:
        for c in s.execute(select(Checkpoint).where(Checkpoint.event_id == event_id)).scalars():
            c.is_finish = False
    c = Checkpoint(event_id=event_id, **body.model_dump())
    s.add(c)
    s.flush()
    return row(c)


@router.patch("/checkpoints/{cp_id}")
def update_checkpoint(cp_id: int, body: CheckpointIn, s: Session = Depends(get_session)):
    c = s.get(Checkpoint, cp_id)
    if c is None:
        raise not_found("checkpoint")
    if body.is_finish:
        for o in s.execute(select(Checkpoint).where(Checkpoint.event_id == c.event_id)).scalars():
            o.is_finish = False
    for k, v in body.model_dump().items():
        setattr(c, k, v)
    s.flush()
    return row(c)


@router.delete("/checkpoints/{cp_id}", status_code=204)
def delete_checkpoint(cp_id: int, s: Session = Depends(get_session)):
    c = s.get(Checkpoint, cp_id)
    if c is None:
        raise not_found("checkpoint")
    s.delete(c)


# ---------------------------------------------------------------- participants
@router.get("/events/{event_id}/participants")
def list_participants(
    event_id: int,
    q: str | None = None,
    limit: int = Query(100, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    s: Session = Depends(get_session),
):
    _event(s, event_id)
    stmt = select(Participant).where(Participant.event_id == event_id)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Participant.bib.ilike(like), Participant.name.ilike(like), Participant.club.ilike(like)))
    total = s.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    items = s.execute(stmt.order_by(Participant.bib).offset(offset).limit(limit)).scalars().all()
    return {"total": total, "items": [row(p) for p in items]}


@router.post("/events/{event_id}/participants", status_code=201)
def add_participant(event_id: int, body: ParticipantIn, s: Session = Depends(get_session)):
    _event(s, event_id)
    exists = s.execute(select(Participant).where(Participant.event_id == event_id, Participant.bib == body.bib)).scalar()
    if exists:
        raise HTTPException(409, f"bib {body.bib} already registered")
    p = Participant(event_id=event_id, **body.model_dump())
    s.add(p)
    s.flush()
    return row(p)


@router.delete("/events/{event_id}/participants", status_code=204)
def clear_participants(event_id: int, s: Session = Depends(get_session)):
    _event(s, event_id)
    s.execute(delete(Participant).where(Participant.event_id == event_id))


_ALIASES = {
    "bib": {"bib", "bib_number", "bibnumber", "number", "no", "race_number", "start_number", "startnumber", "dossard"},
    "name": {"name", "full_name", "fullname", "runner", "athlete", "participant"},
    "first": {"first_name", "firstname", "given_name"},
    "last": {"last_name", "lastname", "surname", "family_name"},
    "gender": {"gender", "sex"},
    "category": {"category", "cat", "age_group", "agegroup", "division", "class"},
    "club": {"club", "team", "affiliation"},
    "wave_start": {"wave_start", "start_time", "wave_time", "starttime"},
}


def _parse_time(v: str, gun_time: float | None) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return float(v)  # epoch seconds
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        pass
    parts = v.split(":")  # offset from gun "0:05:00"
    if gun_time is not None and 2 <= len(parts) <= 3:
        try:
            nums = [float(p) for p in parts]
            secs = nums[-1] + nums[-2] * 60 + (nums[0] * 3600 if len(nums) == 3 else 0)
            return gun_time + secs
        except ValueError:
            return None
    return None


@router.post("/events/{event_id}/participants/import")
async def import_participants(
    event_id: int,
    file: UploadFile = File(...),
    replace: bool = Query(False),
    s: Session = Depends(get_session),
):
    """Import a start list CSV (bib required; name/gender/category/club/wave optional).
    Header names are matched case-insensitively with common aliases."""
    ev = _event(s, event_id)
    raw = await file.read(MAX_START_LIST_BYTES + 1)
    if len(raw) > MAX_START_LIST_BYTES:
        raise HTTPException(413, "start list too large")
    text = None
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise HTTPException(400, "could not decode file")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        raise HTTPException(400, "empty file")
    header = [h.strip().lower().replace(" ", "_").replace("-", "_") for h in rows[0]]
    cols: dict[str, int] = {}
    for key, aliases in _ALIASES.items():
        for i, h in enumerate(header):
            if h in aliases:
                cols[key] = i
                break
    data_rows = rows[1:]
    if "bib" not in cols:
        # header-less single-column list of bibs
        if all(len(r) == 1 for r in rows) and normalize(rows[0][0]):
            cols, data_rows = {"bib": 0}, rows
        else:
            raise HTTPException(400, f"no bib column found in header {rows[0]}")
    if replace:
        s.execute(delete(Participant).where(Participant.event_id == event_id))
    existing = set(s.execute(select(Participant.bib).where(Participant.event_id == event_id)).scalars())
    added, skipped, errors = 0, 0, []
    get = lambda r, k: r[cols[k]].strip() if k in cols and cols[k] < len(r) else ""  # noqa: E731
    for n, r in enumerate(data_rows, 2):
        bib = normalize(get(r, "bib"))
        if not bib or len(bib) > 20:
            errors.append(f"line {n}: invalid bib {get(r, 'bib')!r}")
            continue
        if bib in existing:
            skipped += 1
            continue
        name = get(r, "name") or " ".join(x for x in (get(r, "first"), get(r, "last")) if x) or None
        s.add(Participant(
            event_id=event_id, bib=bib, name=(name or None) and name[:200], gender=get(r, "gender")[:20] or None,
            category=get(r, "category")[:50] or None, club=get(r, "club")[:200] or None,
            wave_start=_parse_time(get(r, "wave_start"), ev.gun_time),
        ))
        existing.add(bib)
        added += 1
    s.flush()
    return {"added": added, "skipped_duplicates": skipped, "errors": errors[:50], "error_count": len(errors),
            "total": len(existing)}


# ---------------------------------------------------------------- passages / results
@router.get("/events/{event_id}/passages")
def list_passages(
    event_id: int,
    request: Request,
    checkpoint_id: int | None = None,
    bib: str | None = None,
    status: str | None = None,
    review: bool = False,
    limit: int = Query(200, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    s: Session = Depends(get_session),
):
    _event(s, event_id)
    st = settings_of(request)
    stmt = select(Passage).where(Passage.event_id == event_id)
    if checkpoint_id is not None:
        stmt = stmt.where(Passage.checkpoint_id == checkpoint_id)
    if bib:
        stmt = stmt.where(Passage.bib == normalize(bib))
    if status:
        stmt = stmt.where(Passage.status == status)
    if review:
        stmt = stmt.where(Passage.status == "auto", or_(Passage.confirmed.is_(False), Passage.bib.is_(None)))
    total = s.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    items = s.execute(stmt.order_by(Passage.time.desc()).offset(offset).limit(limit)).scalars().all()
    out = []
    for p in items:
        d = row(p)
        d["snapshot_url"] = file_url(st, p.snapshot)
        out.append(d)
    return {"total": total, "items": out}


@router.post("/events/{event_id}/passages", status_code=201)
def manual_passage(event_id: int, body: PassageIn, s: Session = Depends(get_session)):
    _event(s, event_id)
    p = record_passage(s, NewPassage(
        event_id=event_id, checkpoint_id=body.checkpoint_id, bib=normalize(body.bib) if body.bib else None,
        time=body.time, confidence=1.0, confirmed=True, mode="manual", status="manual", note=body.note,
    ), dedupe_seconds=0)
    bus.publish(f"event.{event_id}.passage", row(p))
    return row(p)


@router.patch("/passages/{passage_id}")
def update_passage(passage_id: int, body: PassagePatch, s: Session = Depends(get_session)):
    p = s.get(Passage, passage_id)
    if p is None:
        raise not_found("passage")
    data = body.model_dump(exclude_unset=True)
    if "bib" in data:
        new = normalize(data["bib"]) if data["bib"] else None
        if new != p.bib:
            p.bib = new
            p.status = "corrected"
            p.confirmed = True
    if data.get("status"):
        p.status = data["status"]
        if p.status in ("verified", "corrected"):
            p.confirmed = True
    if "time" in data and data["time"] is not None:
        p.time = data["time"]
    if "note" in data:
        p.note = data["note"]
    s.flush()
    bus.publish(f"event.{p.event_id}.passage", row(p))
    return row(p)


@router.get("/events/{event_id}/results")
def results(event_id: int, request: Request, checkpoint_id: int | None = None, s: Session = Depends(get_session)):
    try:
        data = compute_results(s, event_id, checkpoint_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    st = settings_of(request)
    for r in data["results"]:
        r["snapshot_url"] = file_url(st, r.pop("snapshot", None))
    return data


@router.get("/events/{event_id}/results.csv", response_class=PlainTextResponse)
def results_export(event_id: int, checkpoint_id: int | None = None, s: Session = Depends(get_session)):
    try:
        data = compute_results(s, event_id, checkpoint_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    return PlainTextResponse(results_csv(data), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="results_event{event_id}.csv"'})


@router.get("/events/{event_id}/bibs/{bib}")
def bib_timeline(event_id: int, bib: str, request: Request, s: Session = Depends(get_session)):
    """Everything known about one runner: registration, passages, tracks."""
    from ...db.models import TrackRecord

    _event(s, event_id)
    b = normalize(bib)
    st = settings_of(request)
    part = s.execute(select(Participant).where(Participant.event_id == event_id, Participant.bib == b)).scalar()
    passages = s.execute(select(Passage).where(Passage.event_id == event_id, Passage.bib == b).order_by(Passage.time)).scalars().all()
    tracks = s.execute(select(TrackRecord).where(TrackRecord.event_id == event_id, TrackRecord.bib == b)
                       .order_by(TrackRecord.first_seen)).scalars().all()
    return {
        "bib": b,
        "participant": row(part) if part else None,
        "passages": [{**row(p), "snapshot_url": file_url(st, p.snapshot)} for p in passages],
        "tracks": [{**row(t), "snapshot_url": file_url(st, t.snapshot)} for t in tracks],
    }
