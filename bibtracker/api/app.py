"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from sqlalchemy import select, text

from .. import __version__
from ..config import PROJECT_ROOT, Settings, get_settings, load_pipeline_config
from ..db.models import Camera
from ..db.session import dispose, get_engine, init_db, session_scope
from ..logging_setup import setup_logging
from ..services.bus import bus
from ..services.jobs import WorkerPool
from ..services.streams import StreamManager
from ..vision.pipeline import model_status
from .deps import check_api_key
from .routes import cameras, events, jobs

log = logging.getLogger(__name__)

WEB_DIST = PROJECT_ROOT / "web" / "dist"


class PipelineCache:
    """Small LRU of ready pipelines for interactive single-image requests."""

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, factory):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        item = (factory(), threading.Lock())
        with self._lock:
            self._items[key] = item
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return item


def create_app(settings: Settings | None = None, start_workers: bool | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_dirs()
        init_db(settings.resolved_database_url)
        app.state.base_config = load_pipeline_config(settings.pipeline_config)
        app.state.streams = StreamManager(settings)
        app.state.pipelines = PipelineCache()
        run_workers = settings.run_embedded_worker if start_workers is None else start_workers
        app.state.workers = WorkerPool(settings, settings.worker_concurrency) if run_workers else None
        if app.state.workers:
            app.state.workers.start()
        with session_scope() as s:
            for cam in s.execute(select(Camera).where(Camera.autostart.is_(True), Camera.enabled.is_(True))).scalars():
                app.state.streams.start(cam.id)
        log.info("BibTrack %s ready (data=%s)", __version__, settings.data_dir)
        try:
            yield
        finally:
            app.state.streams.shutdown()
            if app.state.workers:
                app.state.workers.stop()
            dispose()

    app = FastAPI(title="BibTrack", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings = settings

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                           allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def auth_and_timing(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path not in ("/api/health", "/api/docs", "/api/openapi.json"):
            provided = request.headers.get("x-api-key") or request.query_params.get("key")
            try:
                check_api_key(settings, provided)
            except HTTPException as e:
                return JSONResponse({"detail": e.detail}, status_code=e.status_code)
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        return response

    @app.exception_handler(ValidationError)
    async def _pyd(_: Request, exc: ValidationError):
        return JSONResponse({"detail": json.loads(exc.json(include_url=False))}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def _req(_: Request, exc: RequestValidationError):
        return JSONResponse({"detail": json.loads(json.dumps(exc.errors(), default=str))}, status_code=422)

    app.include_router(events.router)
    app.include_router(cameras.router)
    app.include_router(jobs.router)

    @app.get("/api/health")
    def health():
        try:
            with get_engine().connect() as c:
                c.execute(text("SELECT 1"))
            db = "ok"
        except Exception as e:  # pragma: no cover
            db = f"error: {e}"
        return {"status": "ok" if db == "ok" else "degraded", "db": db, "version": __version__}

    @app.get("/api/system")
    def system(request: Request):
        import onnxruntime as ort

        cfg = request.app.state.base_config
        ms = model_status(cfg, settings.models_dir)
        if ms["bib_detector"]["available"]:
            strategy = "bib_model"
        elif ms["person_detector"]["available"] and ms["text_ocr"]["available"]:
            strategy = "person_text"
        elif ms["text_ocr"]["available"]:
            strategy = "text"
        else:
            strategy = None
        return {
            "version": __version__,
            "models": ms,
            "auto_strategy": strategy,
            "providers": ort.get_available_providers(),
            "streams": request.app.state.streams.all_status(),
            "workers": settings.worker_concurrency if request.app.state.workers else 0,
            "data_dir": str(settings.data_dir),
            "inbox_dir": str(settings.inbox_dir),
            "pipeline_defaults": cfg.model_dump(),
            "auth": bool(settings.api_key),
        }

    @app.get("/api/files/{path:path}")
    def files(path: str):
        base = settings.data_dir.resolve()
        p = (base / path).resolve()
        if base not in p.parents or not p.is_file():
            raise HTTPException(404, "file not found")
        return FileResponse(p)

    @app.websocket("/api/ws")
    async def ws(websocket: WebSocket):
        try:
            check_api_key(settings, websocket.query_params.get("key"))
        except HTTPException:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        topics = {t for t in (websocket.query_params.get("topics") or "").split(",") if t} or None
        sid, q = bus.subscribe(topics)
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=20)
                    await websocket.send_text(msg)
                except asyncio.TimeoutError:
                    await websocket.send_text(json.dumps({"topic": "ping", "ts": time.time()}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bus.unsubscribe(sid)

    # ---- web UI (single-page app) ---------------------------------------
    if WEB_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(404)
            f = (WEB_DIST / full_path).resolve()
            if full_path and WEB_DIST.resolve() in f.parents and f.is_file():
                return FileResponse(f)
            return FileResponse(WEB_DIST / "index.html")

    return app
