"""Passages and results (rankings, splits, category ranks)."""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Checkpoint, Event, Participant, Passage

log = logging.getLogger(__name__)

PRIMARY_STATUSES = ("auto", "verified", "corrected", "manual")


@dataclass
class NewPassage:
    event_id: int | None
    checkpoint_id: int | None
    bib: str | None
    time: float
    media_time: float | None = None
    confidence: float = 0.0
    confirmed: bool = False
    camera_id: int | None = None
    job_id: int | None = None
    track_id: int | None = None
    media: str | None = None
    mode: str = "line"
    position: list | None = None
    world: list | None = None
    snapshot: str | None = None
    status: str = "auto"
    note: str | None = None


def record_passage(s: Session, p: NewPassage, dedupe_seconds: float, min_lap_seconds: float | None = None) -> Passage:
    """Insert a passage, de-duplicating repeated sightings of the same bib.

    Within ``dedupe_seconds`` of an existing primary passage for the same bib
    at the same checkpoint, the new row is kept for audit with status
    ``duplicate``; the primary keeps the *earliest* time and inherits the
    stronger identification evidence.
    """
    row = Passage(**p.__dict__)
    if p.bib and p.status != "rejected":
        window = dedupe_seconds
        if min_lap_seconds:
            window = min(window, min_lap_seconds) if window else min_lap_seconds
        q = (
            select(Passage)
            .where(
                Passage.bib == p.bib,
                Passage.checkpoint_id.is_(None) if p.checkpoint_id is None else Passage.checkpoint_id == p.checkpoint_id,
                Passage.event_id.is_(None) if p.event_id is None else Passage.event_id == p.event_id,
                Passage.status.in_(PRIMARY_STATUSES),
                Passage.time >= p.time - window,
                Passage.time <= p.time + window,
            )
            .order_by(Passage.time)
        )
        if p.job_id is not None and p.event_id is None:
            q = q.where(Passage.job_id == p.job_id)
        existing = s.execute(q).scalars().first()
        if existing is not None and window > 0:
            if p.time < existing.time and existing.status == "auto":
                # the new sighting is earlier: it becomes primary
                existing.status = "duplicate"
                row.confirmed = row.confirmed or existing.confirmed
                row.confidence = max(row.confidence, existing.confidence)
                row.snapshot = row.snapshot or existing.snapshot
            else:
                row.status = "duplicate"
                if existing.status == "auto":
                    existing.confirmed = existing.confirmed or p.confirmed
                    existing.confidence = max(existing.confidence, p.confidence)
                    existing.snapshot = existing.snapshot or p.snapshot
    s.add(row)
    s.flush()
    return row


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    neg = seconds < 0
    seconds = abs(seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    sec = seconds - h * 3600 - m * 60
    out = f"{h:d}:{m:02d}:{sec:05.2f}"
    return "-" + out if neg else out


def finish_checkpoint(s: Session, event_id: int) -> Checkpoint | None:
    cps = s.execute(select(Checkpoint).where(Checkpoint.event_id == event_id).order_by(Checkpoint.order)).scalars().all()
    if not cps:
        return None
    for c in cps:
        if c.is_finish:
            return c
    return cps[-1]


def compute_results(s: Session, event_id: int, checkpoint_id: int | None = None) -> dict:
    ev = s.get(Event, event_id)
    if ev is None:
        raise LookupError("event not found")
    cps = s.execute(select(Checkpoint).where(Checkpoint.event_id == event_id).order_by(Checkpoint.order)).scalars().all()
    target = None
    if checkpoint_id is not None:
        target = next((c for c in cps if c.id == checkpoint_id), None)
        if target is None:
            raise LookupError("checkpoint not found")
    else:
        target = finish_checkpoint(s, event_id)
    participants = {p.bib: p for p in s.execute(select(Participant).where(Participant.event_id == event_id)).scalars()}

    q = select(Passage).where(
        Passage.event_id == event_id, Passage.status.in_(PRIMARY_STATUSES), Passage.bib.is_not(None)
    )
    rows = s.execute(q.order_by(Passage.time)).scalars().all()
    # earliest primary passage per (checkpoint, bib)
    first: dict[tuple[int | None, str], Passage] = {}
    for r in rows:
        first.setdefault((r.checkpoint_id, r.bib), r)
    target_id = target.id if target else None

    results = []
    for (cp_id, bib), p in first.items():
        if cp_id != target_id:
            continue
        part = participants.get(bib)
        start = part.wave_start if part and part.wave_start else ev.gun_time
        elapsed = p.time - start if start is not None else None
        splits = {}
        for c in cps:
            sp = first.get((c.id, bib))
            if sp is not None:
                splits[str(c.id)] = {
                    "checkpoint": c.name,
                    "time": sp.time,
                    "elapsed": (sp.time - start) if start is not None else None,
                }
        results.append({
            "bib": bib,
            "name": part.name if part else None,
            "gender": part.gender if part else None,
            "category": part.category if part else None,
            "club": part.club if part else None,
            "registered": part is not None,
            "time": p.time,
            "elapsed": elapsed,
            "elapsed_str": fmt_duration(elapsed),
            "confidence": round(p.confidence, 3),
            "confirmed": p.confirmed,
            "status": p.status,
            "passage_id": p.id,
            "snapshot": p.snapshot,
            "splits": splits,
        })
    def key(r):
        return ((r["elapsed"] is None, r["elapsed"] if r["elapsed"] is not None else r["time"]))
    results.sort(key=key)
    g_rank: dict[str, int] = {}
    c_rank: dict[str, int] = {}
    for i, r in enumerate(results, 1):
        r["rank"] = i
        if r["gender"]:
            g_rank[r["gender"]] = g_rank.get(r["gender"], 0) + 1
            r["gender_rank"] = g_rank[r["gender"]]
        if r["category"]:
            c_rank[r["category"]] = c_rank.get(r["category"], 0) + 1
            r["category_rank"] = c_rank[r["category"]]
    unidentified = s.execute(
        select(Passage).where(
            Passage.event_id == event_id,
            Passage.bib.is_(None),
            Passage.status.notin_(("rejected", "duplicate")),
            (Passage.checkpoint_id == target_id) if target_id is not None else Passage.checkpoint_id.is_(None),
        )
    ).scalars().all()
    return {
        "event": {"id": ev.id, "name": ev.name, "gun_time": ev.gun_time},
        "checkpoint": {"id": target.id, "name": target.name} if target else None,
        "checkpoints": [{"id": c.id, "name": c.name, "order": c.order, "distance_m": c.distance_m} for c in cps],
        "results": results,
        "unidentified": len(unidentified),
        "needs_review": sum(1 for r in results if not r["confirmed"]) + len(unidentified),
    }


def results_csv(data: dict) -> str:
    buf = io.StringIO()
    cps = data.get("checkpoints", [])
    w = csv.writer(buf)
    w.writerow(["rank", "bib", "name", "gender", "gender_rank", "category", "category_rank", "club",
                "elapsed", "time_of_day_utc", "confidence", "confirmed"] + [f"split:{c['name']}" for c in cps])
    import datetime as _dt

    for r in data["results"]:
        tod = _dt.datetime.fromtimestamp(r["time"], _dt.timezone.utc).strftime("%H:%M:%S.%f")[:-4]
        splits = [fmt_duration(r["splits"].get(str(c["id"]), {}).get("elapsed")) for c in cps]
        w.writerow([r["rank"], r["bib"], r["name"] or "", r["gender"] or "", r.get("gender_rank", ""),
                    r["category"] or "", r.get("category_rank", ""), r["club"] or "", r["elapsed_str"], tod,
                    r["confidence"], r["confirmed"]] + splits)
    return buf.getvalue()
