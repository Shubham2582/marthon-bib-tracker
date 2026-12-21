"""Builds effective configuration + pipelines for events, cameras and jobs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import PipelineConfig, Settings, load_pipeline_config
from ..db.models import Event, Participant
from ..vision.geometry import CameraGeometryConfig
from ..vision.pipeline import Pipeline


class InputPathError(ValueError):
    pass


def effective_config(base: PipelineConfig, *overrides: dict[str, Any] | None) -> PipelineConfig:
    cfg = base
    for o in overrides:
        cfg = cfg.merged(o)
    return cfg


def start_list(s: Session, event_id: int | None) -> list[str]:
    if event_id is None:
        return []
    return list(s.execute(select(Participant.bib).where(Participant.event_id == event_id)).scalars())


def event_overrides(s: Session, event_id: int | None) -> dict:
    if event_id is None:
        return {}
    ev = s.get(Event, event_id)
    return dict(ev.pipeline or {}) if ev else {}


def make_pipeline(
    settings: Settings,
    cfg: PipelineConfig,
    bibs: list[str],
    geometry: dict | None = None,
) -> Pipeline:
    geo = CameraGeometryConfig.model_validate(geometry) if geometry else None
    if cfg.timing.crossing_mode == "line" and (geo is None or geo.line is None):
        # no timing line drawn: time runners at their clearest view instead of never
        cfg = cfg.merged({"timing": {"crossing_mode": "best_view"}})
    return Pipeline(cfg, settings.models_dir, start_list=bibs, geometry=geo)


def resolve_input(settings: Settings, raw: str) -> Path:
    """Resolve a user-supplied server path, refusing anything outside the
    configured input roots (prevents reading arbitrary server files)."""
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = settings.inbox_dir / p
    p = p.resolve()
    for root in settings.input_roots():
        try:
            p.relative_to(root)
        except ValueError:
            continue
        if not p.exists():
            raise InputPathError(f"input does not exist: {raw}")
        return p
    raise InputPathError(f"input outside allowed roots: {raw}")


def load_base_config(settings: Settings) -> PipelineConfig:
    return load_pipeline_config(settings.pipeline_config)
