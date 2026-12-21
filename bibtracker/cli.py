"""Command line interface.

    bibtrack process ./photos -o ./out                  # offline, no server
    bibtrack process race.mp4 -o ./out --line 0.5,0,0.5,1 --start-list bibs.csv
    bibtrack recognize photo.jpg
    bibtrack serve                                      # API + web UI + embedded worker
    bibtrack worker --concurrency 4                     # extra job workers (scale-out)
    bibtrack models status | bibtrack models export best.pt --name bib_detector
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("bibtrack")


def _parse_time(v: str | None) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.astimezone()  # local time of this machine
        return dt.timestamp()


def _read_start_list(path: str | None) -> list[str]:
    if not path:
        return []
    from .vision.bibtext import normalize

    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(fh, dialect))
    if not rows:
        return out
    header = [h.strip().lower() for h in rows[0]]
    col = next((i for i, h in enumerate(header) if h in ("bib", "bib_number", "number", "start_number", "no")), None)
    data = rows[1:] if col is not None else rows
    col = col or 0
    for r in data:
        if col < len(r) and normalize(r[col]):
            out.append(normalize(r[col]))
    return out


def _geometry(args) -> dict | None:
    if not args.line:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in args.line.split(","))
    except ValueError:
        raise SystemExit("--line must be x1,y1,x2,y2 in normalised (0..1) coordinates")
    return {"line": {"p1": [x1, y1], "p2": [x2, y2], "direction": args.direction}}


# ---------------------------------------------------------------------------
def cmd_process(args) -> int:
    from .config import get_settings, load_pipeline_config
    from .io.sources import IMAGE_EXT, VIDEO_EXT, list_media
    from .services.organizer import BibFolderWriter, safe_name, write_csv
    from .services.processing import PhotoOutcome, run_photos, run_video
    from .services.timing import fmt_duration
    from .vision.geometry import CameraGeometryConfig
    from .vision.pipeline import Pipeline

    settings = get_settings()
    cfg = load_pipeline_config(Path(args.config) if args.config else None)
    if args.organize:
        cfg = cfg.merged({"output": {"organize": args.organize}})
    if args.annotate:
        cfg = cfg.merged({"output": {"save_annotated": True}})
    if args.sample_fps:
        cfg = cfg.merged({"output": {"video_sample_fps": args.sample_fps}})
    if args.crossing_mode:
        cfg = cfg.merged({"timing": {"crossing_mode": args.crossing_mode}})
    models_dir = Path(args.models) if args.models else settings.models_dir
    bibs = _read_start_list(args.start_list)
    geo = _geometry(args)
    if geo is None and cfg.timing.crossing_mode == "line":
        cfg = cfg.merged({"timing": {"crossing_mode": "best_view"}})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    photos, videos = [], []
    for raw in args.inputs:
        p = Path(raw)
        if not p.exists():
            print(f"error: {raw} does not exist", file=sys.stderr)
            return 2
        items = [(f, f.relative_to(p).as_posix()) for f in list_media(p)] if p.is_dir() else [(p, p.name)]
        pre = "" if len(args.inputs) == 1 else safe_name(p.name) + "/"
        for f, rel in items:
            (photos if f.suffix.lower() in IMAGE_EXT else videos if f.suffix.lower() in VIDEO_EXT else []).append((f, pre + rel))
    if not photos and not videos:
        print("error: no supported photos or videos found", file=sys.stderr)
        return 2

    writer = BibFolderWriter(out, cfg.output.organize, cfg.output.unknown_folder)
    factory = lambda: Pipeline(cfg, models_dir, start_list=bibs)  # noqa: E731
    t0 = time.time()
    summary: dict = {"photos": len(photos), "videos": len(videos)}

    if photos:
        rows, per_bib, n = [], {}, [0]

        def on_result(o: PhotoOutcome):
            n[0] += 1
            if o.tags:
                for t in o.tags:
                    rows.append([o.rel, t.bib, t.confidence, t.matched_start_list, t.raw_text])
                    per_bib.setdefault(t.bib, set()).add(o.rel)
            else:
                rows.append([o.rel, "", 0, False, o.error or ""])
            if not args.quiet:
                print(f"\r[{n[0]}/{len(photos)}] {o.rel[:60]:60s} -> {', '.join(o.bibs) or '-'}", end="", flush=True)

        run_photos(photos, factory, cfg, writer, on_result, workers=args.workers)
        if not args.quiet:
            print()
        rows.sort()
        write_csv(out / "photos.csv", ["photo", "bib", "confidence", "in_start_list", "raw_text"], rows)
        write_csv(out / "bibs.csv", ["bib", "photos", "files"],
                  ([b, len(v), ";".join(sorted(v))] for b, v in sorted(per_bib.items())))
        summary["bibs_found"] = len(per_bib)
        summary["unidentified_photos"] = sum(1 for r in rows if not r[1])

    if videos:
        clock = _parse_time(args.clock_start)
        pipeline = Pipeline(cfg, models_dir, start_list=bibs,
                            geometry=CameraGeometryConfig.model_validate(geo) if geo else None)
        passages, tracks = [], []
        for f, rel in videos:
            vstem = safe_name(Path(rel).stem)

            def on_crossing(c, rel=rel, vstem=vstem):
                passages.append({"bib": c.bib, "time": c.wall_time, "video": rel, "video_time": c.pts,
                                 "confidence": c.confidence, "confirmed": c.confirmed, "track": c.track_id})
                if c.snapshot:
                    writer.add_snapshot(c.bib, f"{vstem}_pass_t{c.pts:09.2f}_trk{c.track_id}.jpg", c.snapshot)

            def on_track(t, rel=rel, vstem=vstem):
                tracks.append({"video": rel, "track": t.track_id, "bib": t.bib, "confidence": t.confidence,
                               "confirmed": t.confirmed, "first_video_s": t.first_pts, "last_video_s": t.last_pts,
                               "crossing_video_s": t.crossing_pts, "speed_mps": t.speed_mps,
                               "candidates": t.candidates, "trajectory": t.trajectory})
                for k, (_, jpeg) in enumerate(t.snapshots):
                    writer.add_snapshot(t.bib, f"{vstem}_t{t.best_view_pts:09.2f}_trk{t.track_id}_{k}.jpg", jpeg)

            def prog(frac, rel=rel):
                if not args.quiet:
                    print(f"\r{rel[:50]:50s} {frac*100:5.1f}%", end="", flush=True)

            vs = run_video(f, rel, pipeline, cfg, on_crossing, on_track, prog, clock_start=clock,
                           annotated_path=(out / "annotated" / f"{vstem}.mp4") if args.annotate else None)
            if not args.quiet:
                print(f"\r{rel[:50]:50s} done: {vs.frames} frames, {vs.tracks} runners, "
                      f"{vs.crossings} passages in {vs.seconds:.1f}s")
        # de-duplicate (same bib within window) and rank
        passages.sort(key=lambda p: p["time"])
        seen: dict[str, float] = {}
        ranked = []
        for p in passages:
            if p["bib"] and p["bib"] in seen and p["time"] - seen[p["bib"]] <= cfg.timing.dedupe_seconds:
                continue
            if p["bib"]:
                seen[p["bib"]] = p["time"]
            ranked.append(p)
        gun = _parse_time(args.gun_time) if args.gun_time else clock
        rank = 0
        rows = []
        for p in ranked:
            if p["bib"]:
                rank += 1
            elapsed = p["time"] - gun if gun is not None else p["time"]
            tod = datetime.fromtimestamp(p["time"], timezone.utc).isoformat() if clock is not None else ""
            rows.append([rank if p["bib"] else "", p["bib"] or "UNIDENTIFIED", fmt_duration(elapsed), tod,
                         p["video"], f"{p['video_time']:.3f}", p["confidence"], p["confirmed"]])
        write_csv(out / "results.csv", ["rank", "bib", "elapsed", "time_utc", "video", "video_time_s",
                                        "confidence", "confirmed"], rows)
        (out / "tracks.json").write_text(json.dumps(tracks, indent=1))
        summary.update(passages=len(ranked), identified=rank, tracks=len(tracks))

    summary["seconds"] = round(time.time() - t0, 1)
    summary["output"] = str(out.resolve())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def cmd_recognize(args) -> int:
    import cv2

    from .config import get_settings, load_pipeline_config
    from .io.sources import read_image
    from .vision.annotate import draw_reads
    from .vision.pipeline import Pipeline

    cfg = load_pipeline_config(Path(args.config) if args.config else None)
    p = Pipeline(cfg, Path(args.models) if args.models else get_settings().models_dir,
                 start_list=_read_start_list(args.start_list))
    rc = 0
    for path in args.images:
        img = read_image(Path(path))
        if img is None:
            print(json.dumps({"image": path, "error": "unreadable"}))
            rc = 1
            continue
        r = p.process_image(img)
        print(json.dumps({"image": path, "strategy": r.strategy, "bibs": r.bibs, "ms": round(r.elapsed_ms),
                          "reads": [{"bib": x.text, "raw": x.raw_text, "score": round(x.ocr_score, 3),
                                     "box": [round(v) for v in x.box]} for x in r.reads]}))
        if args.save:
            cv2.imwrite(str(Path(args.save) / (Path(path).stem + "_annotated.jpg")), draw_reads(img, r.reads, r.persons))
    return rc


def cmd_serve(args) -> int:
    import uvicorn

    from .api.app import create_app
    from .config import get_settings

    s = get_settings()
    if args.worker_concurrency:
        s.worker_concurrency = args.worker_concurrency
    if args.no_worker:
        s.run_embedded_worker = False
    app = create_app(s)
    uvicorn.run(app, host=args.host or s.host, port=args.port or s.port, log_config=None,
                proxy_headers=True, timeout_graceful_shutdown=10)
    return 0


def cmd_worker(args) -> int:
    import signal
    import threading

    from .config import get_settings
    from .db.session import init_db
    from .logging_setup import setup_logging
    from .services.jobs import WorkerPool

    s = get_settings()
    setup_logging(s.log_level, s.log_json)
    s.ensure_dirs()
    init_db(s.resolved_database_url)
    pool = WorkerPool(s, args.concurrency)
    pool.start()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("worker running with %d threads (Ctrl+C to stop)", args.concurrency)
    stop.wait()
    pool.stop()
    return 0


def cmd_models(args) -> int:
    from .config import get_settings, load_pipeline_config
    from .vision.pipeline import model_status

    s = get_settings()
    models_dir = Path(args.models) if args.models else s.models_dir
    if args.action == "status":
        print(json.dumps(model_status(load_pipeline_config(), models_dir), indent=2))
        return 0
    if args.action == "export":
        if not args.weights or not args.name:
            print("usage: bibtrack models export WEIGHTS.pt --name bib_detector|digit_detector|person_detector",
                  file=sys.stderr)
            return 2
        try:
            from ultralytics import YOLO
        except ImportError:
            print("export needs: pip install ultralytics", file=sys.stderr)
            return 2
        size = args.imgsz or (320 if args.name == "digit_detector" else 640)
        exported = YOLO(args.weights).export(format="onnx", imgsz=size, dynamic=False, simplify=True, opset=17)
        models_dir.mkdir(parents=True, exist_ok=True)
        dst = models_dir / f"{args.name}.onnx"
        shutil.copy2(exported, dst)
        print(f"installed {dst}")
        return 0
    if args.action == "fetch-person":
        try:
            from ultralytics import YOLO
        except ImportError:
            print("needs: pip install ultralytics (only for this one-time download/export)", file=sys.stderr)
            return 2
        exported = YOLO(args.weights or "yolo11n.pt").export(format="onnx", imgsz=640, simplify=True, opset=17)
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, models_dir / "person_detector.onnx")
        print(f"installed {models_dir / 'person_detector.onnx'}")
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bibtrack", description="Race bib recognition, tracking and timing")
    ap.add_argument("--log-level", default="WARNING")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="offline processing of photos/videos into bib folders")
    p.add_argument("inputs", nargs="+", help="files or folders (photos and/or videos)")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--start-list", help="CSV with a bib column (enables start-list matching)")
    p.add_argument("--config", help="pipeline YAML")
    p.add_argument("--models", help="models directory")
    p.add_argument("--workers", type=int, default=2, help="parallel photo workers")
    p.add_argument("--organize", choices=["copy", "hardlink", "symlink"])
    p.add_argument("--line", help="timing line x1,y1,x2,y2 (normalised) for videos")
    p.add_argument("--direction", choices=["any", "positive", "negative"], default="any")
    p.add_argument("--crossing-mode", choices=["line", "first_seen", "best_view", "last_seen"])
    p.add_argument("--clock-start", help="wall time of the first video frame (ISO 8601 or epoch)")
    p.add_argument("--gun-time", help="race start (ISO 8601 or epoch) for elapsed times")
    p.add_argument("--sample-fps", type=float, help="video frames analysed per second")
    p.add_argument("--annotate", action="store_true", help="also write annotated images/videos")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(fn=cmd_process)

    r = sub.add_parser("recognize", help="print bibs found in images")
    r.add_argument("images", nargs="+")
    r.add_argument("--start-list")
    r.add_argument("--config")
    r.add_argument("--models")
    r.add_argument("--save", help="folder for annotated copies")
    r.set_defaults(fn=cmd_recognize)

    sv = sub.add_parser("serve", help="run API + web UI")
    sv.add_argument("--host")
    sv.add_argument("--port", type=int)
    sv.add_argument("--worker-concurrency", type=int)
    sv.add_argument("--no-worker", action="store_true", help="API only; run jobs in separate 'bibtrack worker' processes")
    sv.set_defaults(fn=cmd_serve)

    w = sub.add_parser("worker", help="run job workers (scale-out)")
    w.add_argument("--concurrency", type=int, default=1)
    w.set_defaults(fn=cmd_worker)

    m = sub.add_parser("models", help="model management")
    m.add_argument("action", choices=["status", "export", "fetch-person"])
    m.add_argument("weights", nargs="?")
    m.add_argument("--name", choices=["bib_detector", "digit_detector", "person_detector"])
    m.add_argument("--imgsz", type=int)
    m.add_argument("--models")
    m.set_defaults(fn=cmd_models)

    args = ap.parse_args(argv)
    if args.cmd not in ("serve", "worker"):
        from .logging_setup import setup_logging

        setup_logging(args.log_level)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
