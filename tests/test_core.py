"""Tracker, voting, geometry, YOLO post-processing, sources, organizer."""

import numpy as np
import pytest

from bibtracker.config import PipelineConfig, TrackingConfig, VotingConfig
from bibtracker.vision.geometry import CalibrationConfig, CameraGeometry, CameraGeometryConfig, LineConfig
from bibtracker.vision.tracker import ByteTracker
from bibtracker.vision.types import BibRead
from bibtracker.vision.voting import BibConsensus
from bibtracker.vision.yolo import OnnxYolo, letterbox, nms


# ---------------------------------------------------------------- tracker
def test_tracker_keeps_identity_with_dropped_frames():
    tr = ByteTracker(TrackingConfig(min_hits=2, max_age_seconds=1.0))
    ids = set()
    t = 0.0
    for i in range(40):
        t += 0.04 if i % 7 else 0.4  # periodic 10-frame gaps (stream hiccups)
        x = 10 + 150 * t  # runners move at constant speed in *time*
        y = 500 - 100 * t
        active, _ = tr.update([(x, 50, x + 40, 150), (y, 60, y + 40, 160)], [0.9, 0.8], t)
        for trk, _ in active:
            ids.add(trk.track_id)
    assert len(ids) == 2


def test_tracker_expires_and_reports_removed():
    tr = ByteTracker(TrackingConfig(min_hits=1, max_age_seconds=0.5))
    tr.update([(0, 0, 10, 10)], [0.9], 0.0)
    tr.update([(0, 0, 10, 10)], [0.9], 0.1)
    _, removed = tr.update([], [], 1.0)
    assert len(removed) == 1 and not tr.tracks


def test_tracker_low_score_recovery():
    tr = ByteTracker(TrackingConfig(min_hits=1))
    tr.update([(0, 0, 50, 100)], [0.9], 0.0)
    active, _ = tr.update([(2, 0, 52, 100)], [0.2], 0.04)  # occluded: weak detection
    assert len(active) == 1 and active[0][0].track_id == 1


def test_tracker_empty_input():
    tr = ByteTracker(TrackingConfig())
    assert tr.update([], [], 0.0) == ([], [])


# ---------------------------------------------------------------- voting
def _read(text, score=0.9, q=0.9, matched=False):
    return BibRead(box=(0, 0, 1, 1), det_score=0.9, text=text, ocr_score=score, quality=q, matched_start_list=matched)


def test_voting_needs_evidence_and_majority():
    c = BibConsensus(VotingConfig(min_votes=2, min_weight=0.9, min_margin=0.6))
    c.add(_read("1234"))
    assert not c.confirmed
    c.add(_read("1234"))
    assert c.confirmed and c.result()[0] == "1234"


def test_voting_sticky_against_brief_misread():
    c = BibConsensus(VotingConfig())
    for _ in range(4):
        c.add(_read("1234"))
    for _ in range(2):
        c.add(_read("1284"))
    bib, conf, ok = c.result()
    assert bib == "1234" and ok


def test_voting_split_evidence_stays_unconfirmed():
    c = BibConsensus(VotingConfig(min_margin=0.7))
    for t in ("1234", "1284", "1234", "1284"):
        c.add(_read(t))
    assert not c.confirmed
    assert c.result()[2] is False


def test_voting_single_strong_read():
    c = BibConsensus(VotingConfig(single_read_confirm_score=0.95))
    c.add(_read("77", score=0.97))
    assert c.confirmed


def test_voting_ignores_unreadable():
    c = BibConsensus(VotingConfig())
    c.add(BibRead((0, 0, 1, 1), 0.9, None, 0.2))
    assert c.result() == (None, 0.0, False) and c.n_unreadable == 1


# ---------------------------------------------------------------- geometry
def test_line_crossing_direction_and_interpolation():
    g = CameraGeometry(CameraGeometryConfig(line=LineConfig(p1=(0.5, 0), p2=(0.5, 1), direction="negative")), 100, 100)
    c = g.crossing((40, 50), (60, 50))
    assert c is not None and abs(c.alpha - 0.5) < 1e-6
    assert g.crossing((60, 50), (40, 50)) is None  # wrong way
    assert g.crossing((10, 50), (30, 50)) is None  # no crossing


def test_line_finite_segment():
    g = CameraGeometry(CameraGeometryConfig(line=LineConfig(p1=(0.5, 0.0), p2=(0.5, 0.4), tolerance=0)), 100, 100)
    assert g.crossing((40, 80), (60, 80)) is None  # passes below the line's end
    assert g.crossing((40, 20), (60, 20)) is not None


def test_homography_maps_to_metres():
    cal = CalibrationConfig(image_points=[(0, 0), (1, 0), (1, 1), (0, 1)],
                            world_points=[(0, 0), (10, 0), (10, 5), (0, 5)])
    g = CameraGeometry(CameraGeometryConfig(calibration=cal), 200, 100)
    wx, wy = g.to_world((100, 50))
    assert abs(wx - 5) < 1e-6 and abs(wy - 2.5) < 1e-6


def test_degenerate_calibration_rejected():
    with pytest.raises(Exception):
        CalibrationConfig(image_points=[(0, 0), (0.5, 0.5), (1, 1), (0.25, 0.25)],
                          world_points=[(0, 0), (1, 1), (2, 2), (3, 3)])


def test_roi_filter():
    g = CameraGeometry(CameraGeometryConfig(roi=[(0, 0), (0.5, 0), (0.5, 1), (0, 1)]), 100, 100)
    assert g.in_roi((10, 10)) and not g.in_roi((90, 10))


# ---------------------------------------------------------------- yolo utils
def test_letterbox_shape_and_nms():
    img = np.zeros((480, 640, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3) and r == 1.0 and py == 80
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7], np.float32), 0.5)
    assert list(keep) == [0, 2]


def test_decode_both_layouts():
    # ultralytics v8 layout (4+nc, N)
    p = np.zeros((6, 100), np.float32)
    p[:4, 3] = [50, 50, 20, 40]
    p[4 + 1, 3] = 0.9
    b, s, c = OnnxYolo._decode(p, 0.5)
    assert len(b) == 1 and c[0] == 1 and np.allclose(b[0], [40, 30, 60, 70])
    # v5 layout (N, 5+nc) with objectness
    q = np.zeros((100, 7), np.float32)
    q[7] = [50, 50, 20, 40, 0.8, 0.1, 0.9]
    b, s, c = OnnxYolo._decode(q, 0.5)
    assert len(b) == 1 and abs(s[0] - 0.72) < 1e-5 and c[0] == 1


# ---------------------------------------------------------------- config
def test_config_overrides_validated():
    cfg = PipelineConfig().merged({"bib": {"max_length": 5}, "tracking": {"max_age_seconds": 3}})
    assert cfg.bib.max_length == 5 and cfg.tracking.max_age_seconds == 3
    with pytest.raises(Exception):
        PipelineConfig().merged({"bib": {"nonsense": 1}})
    with pytest.raises(Exception):
        PipelineConfig().merged({"detection": {"torso_top": 0.9, "torso_bottom": 0.2}})


# ---------------------------------------------------------------- sources / organizer
def test_iter_video_sampling(pan_video):
    from bibtracker.io.sources import iter_video, probe_video

    info = probe_video(pan_video)
    frames = list(iter_video(pan_video, sample_fps=5))
    assert info.fps == pytest.approx(20, abs=0.5)
    assert 13 <= len(frames) <= 17  # 3 s at 5 fps
    pts = [m.pts for _, m in frames]
    assert pts == sorted(pts)
    _, m0 = next(iter(iter_video(pan_video, clock_start=1000.0)))
    assert m0.wall_time == pytest.approx(1000.0 + m0.pts)


def test_classify_sources(tmp_path):
    from bibtracker.io.sources import classify

    assert classify("0") == "webcam"
    assert classify("rtsp://cam/stream") == "stream"
    assert classify("https://x/y.m3u8") == "stream"
    assert classify(str(tmp_path)) == "images"
    assert classify("a.MP4") == "video"
    with pytest.raises(ValueError):
        classify("notes.txt")


def test_live_source_replays_file(pan_video):
    from bibtracker.io.sources import LiveSource

    src = LiveSource(str(pan_video), reconnect=False).start()
    seq, got = 0, 0
    try:
        for _ in range(10):
            frame, meta, seq = src.read(seq, timeout=2)
            if frame is not None:
                got += 1
    finally:
        src.stop()
    assert got >= 5


def test_live_source_bad_url_reports_error():
    from bibtracker.io.sources import LiveSource

    src = LiveSource("rtsp://127.0.0.1:1/none", reconnect=False, open_timeout=2).start()
    frame, _, _ = src.read(0, timeout=8)
    src.stop()
    assert frame is None


def test_organizer_idempotent_and_safe(tmp_path):
    from bibtracker.services.organizer import BibFolderWriter, safe_bib

    src = tmp_path / "p.jpg"
    src.write_bytes(b"x" * 10)
    w = BibFolderWriter(tmp_path / "out")
    assert w.add_photo(src, "a/p.jpg", ["12", "12", "A-7"]) == ["12", "A-7"]
    w.add_photo(src, "a/p.jpg", ["12"])  # repeat: no error
    w.add_photo(src, "b/p.jpg", [])
    files = sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*") if p.is_file())
    assert len(files) == 3 and any("_unidentified" in f for f in files)
    for bad in ("../..", "..", ".", "", "a/b", "_x"):
        with pytest.raises(ValueError):
            safe_bib(bad)
    assert safe_bib("f-2045") == "F-2045"
