"""Configuration.

Two layers:

* :class:`Settings` - process-level settings (paths, database, server) read
  from environment variables prefixed ``BIBTRACK_`` and/or a ``.env`` file.
* :class:`PipelineConfig` - recognition/tracking/timing parameters.  A global
  default comes from ``config/pipeline.yaml`` (or ``BIBTRACK_PIPELINE_CONFIG``)
  and every job / camera may carry partial overrides that are deep-merged on
  top of it.  All values are validated, so a bad override is rejected at the
  API boundary instead of crashing a worker later.
"""

from __future__ import annotations

import copy
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------
# Pipeline configuration
# --------------------------------------------------------------------------


class ModelsConfig(_Strict):
    """Model files. Relative paths resolve against ``Settings.models_dir``.

    A missing optional model simply disables that stage; the pipeline picks
    the best strategy for whatever is available (see ``RegionStrategy``).
    """

    bib_detector: str | None = "bib_detector.onnx"
    digit_detector: str | None = "digit_detector.onnx"
    person_detector: str | None = "person_detector.onnx"
    providers: list[str] = Field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        description="ONNX Runtime execution providers in priority order",
    )
    intra_op_threads: int = Field(0, ge=0, le=64)


class DetectionConfig(_Strict):
    strategy: Literal["auto", "bib_model", "person_text", "text"] = "auto"
    bib_conf: float = Field(0.30, gt=0, lt=1)
    bib_iou: float = Field(0.50, gt=0, lt=1)
    bib_input_size: int = Field(640, ge=160, le=2048)
    person_conf: float = Field(0.35, gt=0, lt=1)
    person_iou: float = Field(0.50, gt=0, lt=1)
    person_input_size: int = Field(640, ge=160, le=2048)
    min_person_height: int = Field(60, ge=8)
    min_bib_height: int = Field(12, ge=4)
    bib_padding: float = Field(0.08, ge=0, le=0.5)
    # Torso search window inside a person box (fractions of person height)
    torso_top: float = Field(0.15, ge=0, le=1)
    torso_bottom: float = Field(0.75, ge=0, le=1)
    full_frame_text_fallback: bool = True
    max_text_regions: int = Field(40, ge=1, le=500)

    @model_validator(mode="after")
    def _torso(self) -> DetectionConfig:
        if self.torso_bottom <= self.torso_top:
            raise ValueError("torso_bottom must be greater than torso_top")
        return self


class RecognitionConfig(_Strict):
    engines: list[Literal["ocr", "digits"]] = Field(default_factory=lambda: ["ocr", "digits"])
    min_ocr_score: float = Field(0.55, ge=0, le=1)
    digit_conf: float = Field(0.40, gt=0, lt=1)
    digit_input_size: int = Field(320, ge=64, le=1024)
    upscale_min_height: int = Field(64, ge=16, le=512)
    enhance_retry: bool = True
    max_reads_per_frame: int = Field(64, ge=1, le=1000)


class BibRulesConfig(_Strict):
    """What a valid bib looks like for this event."""

    pattern: str = Field(
        r"^[A-Z]{0,2}-?\d{1,6}[A-Z]?$",
        description="Regex a normalised bib must fully match",
    )
    min_length: int = Field(1, ge=1, le=20)
    max_length: int = Field(8, ge=1, le=20)
    allow_letters: bool = True
    require_digit_majority: bool = Field(
        True, description="reject strings with more letters than digits (sponsor/name text)"
    )
    strip_leading_zeros: bool = False
    start_list_only: bool = False
    start_list_max_distance: float = Field(1.0, ge=0, le=3)

    @field_validator("pattern")
    @classmethod
    def _valid_regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:  # pragma: no cover - message path
            raise ValueError(f"invalid regex: {exc}") from exc
        return v

    @model_validator(mode="after")
    def _lengths(self) -> BibRulesConfig:
        if self.max_length < self.min_length:
            raise ValueError("max_length must be >= min_length")
        return self


class TrackingConfig(_Strict):
    high_thresh: float = Field(0.5, gt=0, lt=1)
    low_thresh: float = Field(0.1, gt=0, lt=1)
    new_track_thresh: float = Field(0.55, gt=0, le=1)
    match_iou: float = Field(0.25, gt=0, lt=1)
    max_age_seconds: float = Field(1.5, gt=0, le=60)
    min_hits: int = Field(2, ge=1, le=50)
    stitch_seconds: float = Field(
        3.0, ge=0, le=60,
        description="max gap to infer a line crossing across a track break (occlusion, dropped frames)",
    )


class VotingConfig(_Strict):
    min_votes: int = Field(2, ge=1, le=100)
    min_weight: float = Field(0.9, ge=0)
    min_margin: float = Field(0.6, ge=0, le=1, description="winner share of total weight")
    single_read_confirm_score: float = Field(
        0.97, ge=0, le=1, description="a single read this strong confirms immediately"
    )
    max_reads_per_track: int = Field(200, ge=10, le=10000)


class TimingConfig(_Strict):
    crossing_mode: Literal["line", "first_seen", "best_view", "last_seen"] = "line"
    dedupe_seconds: float = Field(30.0, ge=0, description="same bib, same checkpoint window")
    min_lap_seconds: float | None = Field(None, ge=0, description="enables laps when set")


class OutputConfig(_Strict):
    organize: Literal["copy", "hardlink", "symlink"] = "hardlink"
    save_crops: bool = True
    save_annotated: bool = False
    unknown_folder: str = "_unidentified"
    jpeg_quality: int = Field(90, ge=30, le=100)
    video_sample_fps: float = Field(8.0, gt=0, le=120)
    video_snapshot_per_bib: int = Field(3, ge=1, le=50)


class PipelineConfig(_Strict):
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    recognition: RecognitionConfig = Field(default_factory=RecognitionConfig)
    bib: BibRulesConfig = Field(default_factory=BibRulesConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    voting: VotingConfig = Field(default_factory=VotingConfig)
    timing: TimingConfig = Field(default_factory=TimingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def merged(self, overrides: dict[str, Any] | None) -> PipelineConfig:
        if not overrides:
            return self
        return PipelineConfig.model_validate(deep_merge(self.model_dump(), overrides))


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# --------------------------------------------------------------------------
# Process settings
# --------------------------------------------------------------------------


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIBTRACK_", env_file=".env", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "var"
    models_dir: Path = PROJECT_ROOT / "models"
    database_url: str | None = None  # default: sqlite file inside data_dir
    pipeline_config: Path | None = None

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=list)
    api_key: str | None = None  # when set, all /api calls need X-API-Key
    max_upload_mb: int = 4096

    run_embedded_worker: bool = True  # the API process also executes jobs
    worker_concurrency: int = Field(1, ge=1, le=64)
    job_lease_seconds: int = Field(120, ge=10)
    allowed_input_roots: list[Path] = Field(
        default_factory=list,
        description="server-side folders jobs may read from (empty = data_dir/inbox only)",
    )
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'bibtrack.db').as_posix()}"

    def input_roots(self) -> list[Path]:
        roots = [self.inbox_dir, self.uploads_dir, *self.allowed_input_roots]
        return [Path(r).resolve() for r in roots]

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.uploads_dir, self.outputs_dir, self.inbox_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_pipeline_config(path: Path | None = None) -> PipelineConfig:
    """Load the global pipeline config; missing file -> built-in defaults."""
    candidates = [path, get_settings().pipeline_config, PROJECT_ROOT / "config" / "pipeline.yaml"]
    env = os.environ.get("BIBTRACK_PIPELINE_CONFIG")
    if env:
        candidates.insert(0, Path(env))
    for c in candidates:
        if c and Path(c).is_file():
            with open(c, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            return PipelineConfig.model_validate(data)
    return PipelineConfig()
