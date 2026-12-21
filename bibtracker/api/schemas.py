"""Request/response models (validated at the API boundary)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import PipelineConfig
from ..vision.bibtext import normalize
from ..vision.geometry import CameraGeometryConfig


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _validate_overrides(v: dict[str, Any] | None) -> dict[str, Any]:
    if not v:
        return {}
    PipelineConfig().merged(v)  # raises ValidationError on bad keys / values
    return v


class EventIn(_In):
    name: str = Field(min_length=1, max_length=200)
    date: str | None = Field(None, max_length=20)
    timezone: str = Field("UTC", max_length=64)
    gun_time: float | None = Field(None, description="UTC epoch seconds of the start gun")
    pipeline: dict[str, Any] = Field(default_factory=dict)

    @field_validator("pipeline")
    @classmethod
    def _pipeline(cls, v):
        return _validate_overrides(v)


class EventPatch(_In):
    name: str | None = Field(None, min_length=1, max_length=200)
    date: str | None = None
    timezone: str | None = None
    gun_time: float | None = None
    pipeline: dict[str, Any] | None = None

    @field_validator("pipeline")
    @classmethod
    def _p(cls, v):
        return None if v is None else _validate_overrides(v)


class CheckpointIn(_In):
    name: str = Field(min_length=1, max_length=100)
    order: int = 0
    distance_m: float | None = Field(None, ge=0)
    is_finish: bool = False


class ParticipantIn(_In):
    bib: str = Field(min_length=1, max_length=20)
    name: str | None = Field(None, max_length=200)
    gender: str | None = Field(None, max_length=20)
    category: str | None = Field(None, max_length=50)
    club: str | None = Field(None, max_length=200)
    wave_start: float | None = None

    @field_validator("bib")
    @classmethod
    def _bib(cls, v: str) -> str:
        n = normalize(v)
        if not n:
            raise ValueError("bib must contain letters or digits")
        return n


class CameraIn(_In):
    event_id: int
    checkpoint_id: int | None = None
    name: str = Field(min_length=1, max_length=100)
    source_uri: str = Field(min_length=1, max_length=2000)
    enabled: bool = True
    autostart: bool = False
    max_fps: float = Field(10.0, gt=0, le=60)
    geometry: dict[str, Any] = Field(default_factory=dict)
    pipeline: dict[str, Any] = Field(default_factory=dict)
    clock_offset: float = Field(0.0, ge=-86400, le=86400)
    record_snapshots: bool = True

    @field_validator("geometry")
    @classmethod
    def _geo(cls, v):
        if v:
            CameraGeometryConfig.model_validate(v)
        return v or {}

    @field_validator("pipeline")
    @classmethod
    def _pipeline(cls, v):
        return _validate_overrides(v)


class CameraPatch(_In):
    checkpoint_id: int | None = None
    name: str | None = Field(None, min_length=1, max_length=100)
    source_uri: str | None = Field(None, min_length=1, max_length=2000)
    enabled: bool | None = None
    autostart: bool | None = None
    max_fps: float | None = Field(None, gt=0, le=60)
    geometry: dict[str, Any] | None = None
    pipeline: dict[str, Any] | None = None
    clock_offset: float | None = Field(None, ge=-86400, le=86400)
    record_snapshots: bool | None = None

    @field_validator("geometry")
    @classmethod
    def _geo(cls, v):
        if v:
            CameraGeometryConfig.model_validate(v)
        return v

    @field_validator("pipeline")
    @classmethod
    def _p(cls, v):
        return None if v is None else _validate_overrides(v)


class JobIn(_In):
    name: str = Field("", max_length=200)
    event_id: int | None = None
    checkpoint_id: int | None = None
    inputs: list[str] = Field(min_length=1, max_length=1000, description="server paths or upload ids")
    clock_start: float | None = Field(None, description="UTC epoch of the first video frame")
    geometry: dict[str, Any] = Field(default_factory=dict, description="timing line etc. for video inputs")
    pipeline: dict[str, Any] = Field(default_factory=dict)
    workers: int = Field(1, ge=1, le=16)

    @field_validator("geometry")
    @classmethod
    def _geo(cls, v):
        if v:
            CameraGeometryConfig.model_validate(v)
        return v or {}

    @field_validator("pipeline")
    @classmethod
    def _pipeline(cls, v):
        return _validate_overrides(v)


class PassageIn(_In):
    checkpoint_id: int | None = None
    bib: str | None = Field(None, max_length=20)
    time: float
    note: str | None = Field(None, max_length=500)


class PassagePatch(_In):
    bib: str | None = Field(None, max_length=20)
    status: Literal["auto", "verified", "corrected", "rejected", "manual", "duplicate"] | None = None
    time: float | None = None
    note: str | None = Field(None, max_length=500)


class ProbeIn(_In):
    uri: str = Field(min_length=1, max_length=2000)
