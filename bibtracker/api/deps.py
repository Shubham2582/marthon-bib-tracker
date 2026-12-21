"""Shared API helpers."""

from __future__ import annotations

import hmac
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from sqlalchemy import inspect as sa_inspect

from ..config import Settings


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def check_api_key(settings: Settings, provided: str | None) -> None:
    if not settings.api_key:
        return
    if not provided or not hmac.compare_digest(provided.encode(), settings.api_key.encode()):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def row(obj: Any) -> dict:
    """ORM row -> plain dict of its column values."""
    return {c.key: getattr(obj, c.key) for c in sa_inspect(obj).mapper.column_attrs}


def file_url(settings: Settings, path: str | None) -> str | None:
    if not path:
        return None
    try:
        rel = Path(path).resolve().relative_to(settings.data_dir.resolve())
    except ValueError:
        return None
    return "/api/files/" + rel.as_posix()


def not_found(what: str = "resource") -> HTTPException:
    return HTTPException(status_code=404, detail=f"{what} not found")
