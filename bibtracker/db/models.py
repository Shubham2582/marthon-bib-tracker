"""Relational schema. Times are UTC epoch seconds (float) for precision and
portability across SQLite and PostgreSQL."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now() -> float:
    return time.time()


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    date: Mapped[str | None] = mapped_column(String(20))
    timezone: Mapped[str] = mapped_column(String(64), default="UTC")
    gun_time: Mapped[float | None] = mapped_column(Float)
    pipeline: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # PipelineConfig overrides
    created_at: Mapped[float] = mapped_column(Float, default=now)

    participants: Mapped[list[Participant]] = relationship(back_populates="event", cascade="all, delete-orphan")
    checkpoints: Mapped[list[Checkpoint]] = relationship(
        back_populates="event", cascade="all, delete-orphan", order_by="Checkpoint.order"
    )
    cameras: Mapped[list[Camera]] = relationship(back_populates="event", cascade="all, delete-orphan")


class Participant(Base):
    __tablename__ = "participants"
    __table_args__ = (UniqueConstraint("event_id", "bib", name="uq_participant_bib"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    bib: Mapped[str] = mapped_column(String(20))
    name: Mapped[str | None] = mapped_column(String(200))
    gender: Mapped[str | None] = mapped_column(String(20))
    category: Mapped[str | None] = mapped_column(String(50))
    club: Mapped[str | None] = mapped_column(String(200))
    wave_start: Mapped[float | None] = mapped_column(Float)

    event: Mapped[Event] = relationship(back_populates="participants")


class Checkpoint(Base):
    __tablename__ = "checkpoints"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    order: Mapped[int] = mapped_column(Integer, default=0)
    distance_m: Mapped[float | None] = mapped_column(Float)
    is_finish: Mapped[bool] = mapped_column(Boolean, default=False)

    event: Mapped[Event] = relationship(back_populates="checkpoints")


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    checkpoint_id: Mapped[int | None] = mapped_column(ForeignKey("checkpoints.id", ondelete="SET NULL"))
    name: Mapped[str] = mapped_column(String(100))
    source_uri: Mapped[str] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    autostart: Mapped[bool] = mapped_column(Boolean, default=False)
    max_fps: Mapped[float] = mapped_column(Float, default=10.0)
    geometry: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # CameraGeometryConfig
    pipeline: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    clock_offset: Mapped[float] = mapped_column(Float, default=0.0)  # seconds added to capture time
    record_snapshots: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[float] = mapped_column(Float, default=now)

    event: Mapped[Event] = relationship(back_populates="cameras")


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_created", "status", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"), index=True)
    checkpoint_id: Mapped[int | None] = mapped_column(ForeignKey("checkpoints.id", ondelete="SET NULL"))
    name: Mapped[str] = mapped_column(String(200), default="")
    kind: Mapped[str] = mapped_column(String(20))  # photos | video | mixed
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    inputs: Mapped[list[Any]] = mapped_column(JSON, default=list)
    options: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    output_dir: Mapped[str | None] = mapped_column(Text)
    total: Mapped[int] = mapped_column(Integer, default=0)
    processed: Mapped[int] = mapped_column(Integer, default=0)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    lease_owner: Mapped[str | None] = mapped_column(String(100))
    lease_expires: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[float] = mapped_column(Float, default=now)
    started_at: Mapped[float | None] = mapped_column(Float)
    finished_at: Mapped[float | None] = mapped_column(Float)


class PhotoTag(Base):
    """A bib found in a photo (photo-gallery use case)."""

    __tablename__ = "photo_tags"
    __table_args__ = (Index("ix_photo_tags_job_bib", "job_id", "bib"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    media: Mapped[str] = mapped_column(Text)  # path relative to job input root
    bib: Mapped[str | None] = mapped_column(String(20), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    matched_start_list: Mapped[bool] = mapped_column(Boolean, default=False)
    box: Mapped[list[Any]] = mapped_column(JSON, default=list)
    raw_text: Mapped[str | None] = mapped_column(String(100))


class TrackRecord(Base):
    """One tracked runner from a video job or a live camera."""

    __tablename__ = "tracks"
    __table_args__ = (Index("ix_tracks_event_bib", "event_id", "bib"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"))
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), index=True)
    session: Mapped[str | None] = mapped_column(String(40))  # stream run id
    media: Mapped[str | None] = mapped_column(Text)  # source video (jobs)
    track_key: Mapped[int] = mapped_column(Integer)
    bib: Mapped[str | None] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    first_seen: Mapped[float] = mapped_column(Float)
    last_seen: Mapped[float] = mapped_column(Float)
    first_pts: Mapped[float] = mapped_column(Float, default=0.0)
    last_pts: Mapped[float] = mapped_column(Float, default=0.0)
    best_view: Mapped[float | None] = mapped_column(Float)
    crossing_time: Mapped[float | None] = mapped_column(Float)
    n_frames: Mapped[int] = mapped_column(Integer, default=0)
    n_reads: Mapped[int] = mapped_column(Integer, default=0)
    speed_mps: Mapped[float | None] = mapped_column(Float)
    candidates: Mapped[list[Any]] = mapped_column(JSON, default=list)
    trajectory: Mapped[list[Any]] = mapped_column(JSON, default=list)
    snapshot: Mapped[str | None] = mapped_column(Text)


class Passage(Base):
    """A timing event: a runner (maybe unidentified) passed a checkpoint."""

    __tablename__ = "passages"
    __table_args__ = (Index("ix_passages_event_cp_time", "event_id", "checkpoint_id", "time"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    checkpoint_id: Mapped[int | None] = mapped_column(ForeignKey("checkpoints.id", ondelete="SET NULL"))
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    track_id: Mapped[int | None] = mapped_column(ForeignKey("tracks.id", ondelete="SET NULL"))
    media: Mapped[str | None] = mapped_column(Text)
    bib: Mapped[str | None] = mapped_column(String(20), index=True)
    time: Mapped[float] = mapped_column(Float)
    media_time: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    # auto | verified | corrected | rejected | manual | duplicate
    status: Mapped[str] = mapped_column(String(20), default="auto")
    mode: Mapped[str] = mapped_column(String(20), default="line")
    position: Mapped[list[Any] | None] = mapped_column(JSON)
    world: Mapped[list[Any] | None] = mapped_column(JSON)
    snapshot: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[float] = mapped_column(Float, default=now)
