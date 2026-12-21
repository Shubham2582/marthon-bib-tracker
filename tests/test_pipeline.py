"""End-to-end recognition on synthetic race imagery."""


from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import MODELS, needs_person_model
from synth import FIXTURES, bus_with_bibs, render_bib

from bibtracker.config import PipelineConfig
from bibtracker.vision.geometry import CameraGeometryConfig, LineConfig
from bibtracker.vision.pipeline import Pipeline
from bibtracker.vision.types import FrameMeta


@pytest.fixture(scope="module")
def person_pipeline():
    if not (MODELS / "person_detector.onnx").is_file():
        pytest.skip("person model not installed")
    return Pipeline(PipelineConfig(), MODELS)


@needs_person_model
@pytest.mark.parametrize("bibs", [("1234", "507", "A2045"), ("4521", "9", "77777"), ("88", "1234", "F-310")])
def test_photo_person_text_strategy(person_pipeline, bibs):
    r = person_pipeline.process_image(bus_with_bibs(bibs))
    assert r.strategy == "person_text"
    assert set(r.bibs) == set(bibs)


@needs_person_model
def test_photo_without_bibs_finds_nothing(person_pipeline):
    r = person_pipeline.process_image(cv2.imread(str(FIXTURES / "bus.jpg")))
    assert r.bibs == []


@needs_person_model
def test_start_list_resolves_ambiguous_prefix():
    p = Pipeline(PipelineConfig(), MODELS, start_list=["B907", "3418", "72"])
    img = bus_with_bibs(("3418", "72", "B907"))
    r = p.process_image(img)
    assert set(r.bibs) == {"3418", "72", "B907"}
    assert all(x.matched_start_list for x in r.reads if x.text)


def test_text_strategy_without_any_detector(tmp_path):
    """No person/bib model at all: full-frame text detection still works (close-up photos)."""
    cfg = PipelineConfig().merged({"models": {"person_detector": None, "bib_detector": None, "digit_detector": None}})
    p = Pipeline(cfg, tmp_path)
    assert p.strategy == "text"
    img = np.full((480, 640, 3), 90, np.uint8)
    img[140:340, 170:470] = render_bib("2718", 300, 200)
    r = p.process_image(img)
    assert r.bibs == ["2718"]


def test_text_strategy_tracks_in_video(tmp_path):
    cfg = PipelineConfig().merged({"models": {"person_detector": None, "bib_detector": None, "digit_detector": None}})
    geo = CameraGeometryConfig(line=LineConfig(p1=(0.5, 0), p2=(0.5, 1)))
    p = Pipeline(cfg, tmp_path, geometry=geo)
    bib = render_bib("615", 150, 100)
    events = []
    for i in range(22):
        f = np.full((360, 640, 3), 70, np.uint8)
        x = 20 + i * 20
        f[130:230, x:x + 150] = bib
        events += p.process_frame(f, FrameMeta(i, i * 0.1, 100 + i * 0.1)).crossings
    c, _ = p.finish()
    events += c
    assert [e.bib for e in events] == ["615"]
    assert events[0].confirmed


@needs_person_model
def test_video_tracking_line_crossing_and_order(person_pipeline, pan_video):
    from bibtracker.io.sources import iter_video

    geo = CameraGeometryConfig(line=LineConfig(p1=(0.5, 0), p2=(0.5, 1), direction="negative"))
    p = Pipeline(PipelineConfig(), MODELS, geometry=geo)
    events, tracks = [], []
    for frame, meta in iter_video(pan_video, clock_start=1000.0):
        r = p.process_frame(frame, meta)
        events += r.crossings
        tracks += r.finished
    c, t = p.finish()
    events += c
    tracks += t
    named = [e for e in events if e.bib]
    assert [e.bib for e in sorted(named, key=lambda e: e.wall_time)] == ["A2045", "507", "1234"]
    assert all(e.confirmed for e in named)
    assert all(1000 < e.wall_time < 1003.1 for e in named)
    # one runner without a bib crosses too: reported as an unidentified passage
    assert sum(1 for e in events if e.bib is None) <= 1
    assert {t.bib for t in tracks if t.bib} == {"A2045", "507", "1234"}


@needs_person_model
def test_wrong_direction_ignored(pan_video):
    from bibtracker.io.sources import iter_video

    geo = CameraGeometryConfig(line=LineConfig(p1=(0.5, 0), p2=(0.5, 1), direction="positive"))
    p = Pipeline(PipelineConfig(), MODELS, geometry=geo)
    events = []
    for frame, meta in iter_video(pan_video, sample_fps=10):
        events += p.process_frame(frame, meta).crossings
    events += p.finish()[0]
    assert events == []


def test_pipeline_rejects_bad_input(tmp_path):
    cfg = PipelineConfig().merged({"models": {"person_detector": None, "bib_detector": None, "digit_detector": None}})
    p = Pipeline(cfg, tmp_path)
    with pytest.raises(ValueError):
        p.process_image(np.zeros((10, 10), np.uint8))


def test_explicit_strategy_without_model_fails_fast(tmp_path):
    cfg = PipelineConfig().merged({"detection": {"strategy": "bib_model"}})
    with pytest.raises(RuntimeError):
        Pipeline(cfg, tmp_path)


def _occluded_run(stitch_seconds: float):
    """Bib moves left->right; frames around the line are occluded, so the
    tracker loses the runner and re-acquires it as a new track after the line."""
    cfg = PipelineConfig().merged({
        "models": {"person_detector": None, "bib_detector": None, "digit_detector": None},
        "tracking": {"max_age_seconds": 0.3, "stitch_seconds": stitch_seconds},
    })
    geo = CameraGeometryConfig(line=LineConfig(p1=(0.5, 0), p2=(0.5, 1), direction="negative", tolerance=0.0))
    p = Pipeline(cfg, Path("/nonexistent"), geometry=geo)
    bib = render_bib("615", 150, 100)
    events, tracks = [], set()
    for i in range(22):
        f = np.full((360, 640, 3), 70, np.uint8)
        x = 20 + i * 20
        if not 9 <= i <= 13:  # occluded while crossing x=320
            f[130:230, x:x + 150] = bib
        r = p.process_frame(f, FrameMeta(i, i * 0.1, 100 + i * 0.1))
        events += r.crossings
        tracks |= {t.track_id for t in r.tracks}
    events += p.finish()[0]
    return events, tracks


def test_crossing_inferred_across_track_break():
    events, tracks = _occluded_run(stitch_seconds=3.0)
    assert len(tracks) >= 2, "scenario must actually split the track"
    assert [e.bib for e in events] == ["615"]
    # anchor (bib centre x = x+75) reaches 320 at i = 11.25 -> t = 101.125 s
    assert abs(events[0].wall_time - 101.125) < 0.15


def test_no_stitching_when_disabled():
    events, _ = _occluded_run(stitch_seconds=0.0)
    assert events == []
