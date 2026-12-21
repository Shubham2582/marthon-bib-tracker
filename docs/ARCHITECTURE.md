# Architecture

## Stack and why

| Layer | Choice | Reason |
|---|---|---|
| Inference | **ONNX Runtime** (CPU / CUDA / TensorRT EPs) | one model format everywhere, no PyTorch at runtime (small images, fast start), thread-safe sessions |
| Detection | YOLO11 (Ultralytics export) - person (COCO) + optional bib/digit models | the project's own trained models plug in; a pretrained person model covers unseen bib designs |
| OCR | PP-OCRv3 DB detector + CRNN recogniser (`rapidocr-onnxruntime`) | strong scene-text accuracy, alphanumeric, models bundled in the wheel (fully offline) |
| Tracking | ByteTrack-style, own implementation (Kalman on real timestamps, Hungarian via SciPy) | robust to variable FPS and dropped frames; no fragile third-party API |
| API | FastAPI + Uvicorn, Pydantic v2 validation | async WebSockets/MJPEG next to threaded CV work; OpenAPI docs at `/api/docs` |
| Storage | SQLAlchemy 2 - SQLite (WAL) by default, PostgreSQL for scale | zero-setup offline; the same code scales out |
| Queue | DB-backed jobs with leases + heartbeats | no extra broker to operate; crash-safe; horizontal workers |
| UI | React 18 + TypeScript + Vite, served by the API | single deployable; strict typing; no runtime CDN (offline) |
| Packaging | Docker (CPU, GPU), compose with scale profile, CI (pytest, ruff, web build) | |

## Package layout

```
bibtracker/
  config.py            Settings (env) + PipelineConfig (validated, deep-mergeable overrides)
  vision/
    yolo.py            ONNX YOLO (v8/11 and v5 output layouts), letterbox, NMS; .pt via ultralytics (optional)
    ocr.py             TextEngine (detect / recognise / verify), DigitReader (multi-line clustering)
    bibtext.py         normalisation, confusion-aware variants, event rules, StartList matcher
    recognize.py       region -> BibReads (upscale, enhance retry, engine fusion, quality)
    tracker.py         ByteTracker + time-aware Kalman filter
    voting.py          per-track bib consensus (confirmation, stickiness)
    geometry.py        timing line, direction, ROI, homography (metres)
    pipeline.py        strategy selection, photo mode, video/stream mode, crossings, track summaries
  io/sources.py        video iteration with PTS + sampling, LiveSource (latest frame, reconnect)
  services/
    processing.py      DB-free photo/video runners (used by CLI and jobs)
    organizer.py       bib folder writer (hardlink/copy, idempotent, atomic, safe names)
    timing.py          passages (dedupe, laps), results (ranks, categories, splits), CSV
    jobs.py            job queue (claim, lease, heartbeat, resume, cancel) + worker pool
    streams.py         live camera runners, preview, passages, events
    bus.py             thread -> asyncio pub/sub for WebSockets (bounded queues)
  api/                 FastAPI app, routes (events, cameras, jobs), schemas, auth
  cli.py               bibtrack process | recognize | serve | worker | models
web/                   React UI
```

## Recognition pipeline

1. **Region proposal** (strategy):
   * `bib_model`: YOLO bib boxes; each bib is attached to the person box that contains ≥60% of it. Persons without a readable bib get a torso-window OCR fallback.
   * `person_text`: torso window (15-75% of person height) → text detection.
   * `text`: full-frame text detection; text boxes become the tracked subjects.
2. **Recognition** (`recognize.py`): crops are upscaled to a target height, text lines are detected and rectified (perspective), then recognised upright (180° only when clearly better). Short or weak strings are verified by tiling. An enhanced (CLAHE + unsharp) retry runs when confidence is low. With a digit model, its line-clustered output is fused with OCR (agreement raises confidence).
3. **Validation** (`bibtext.py`): each OCR line is tokenised, normalised and expanded into plausible re-readings (penalised). Readings must match the event rules (regex, lengths, letters, digit majority). With a start list they snap to the unique closest registered bib.
4. **Scoring**: OCR score × rule penalty × size prior (bib numbers are the largest text) × image quality (text height, sharpness).

## Video / live

* **Tracking**: ByteTrack two-stage association (high, then low-score detections for occluded runners); expiry in seconds.
* **Recognition budget**: unconfirmed and larger tracks are read first; confirmed tracks are re-verified once per second, which keeps the cost bounded in packs.
* **Voting**: weights accumulate per candidate. A bib is confirmed with `min_votes`, `min_weight` and `min_margin` (or one very clean, uncontested read). After that it is replaced only on clear domination.
* **Timing**: the anchor (bottom-centre: the feet) is tested against the timing *segment*, in the allowed direction. Crossing time is interpolated between the two frames. A crossing is emitted as soon as the bib is confirmed; otherwise at track end, flagged unconfirmed, or as *unidentified*. Track breaks around the line are bridged by bib-level stitching. Other modes: `first_seen`, `best_view`, `last_seen`.
* **Clock**: live frames are stamped with capture wall time (+ per-camera offset); files use media PTS + `clock_start`.

## Data model

`events` 1-n `checkpoints`, `participants`, `cameras`; `jobs` 1-n `photo_tags`, `tracks`, `passages`. Passage `status`: `auto | verified | corrected | manual | rejected | duplicate`. Results use the earliest *primary* passage per (checkpoint, bib), so duplicates can never double count, even if two workers race.

## Failure handling

| Failure | Behaviour |
|---|---|
| Corrupt / unreadable photo | recorded with an error, batch continues |
| Corrupt video packets | skipped (tolerates bursts); end detection by frame count |
| Worker crash | lease expires → job re-queued (max 3 attempts); photos resume, partial video output is cleaned and redone (verified on PostgreSQL: worker SIGKILLed mid-batch, second worker finished it with no duplicate or missing photos) |
| Lease stolen / lost | worker stops cooperatively; never overwrites the new owner's state |
| Stream drop | reconnect with exponential backoff capped at 5 s (verified: RTSP server killed and restarted, camera live again within seconds, timing resumes); latest-frame policy prevents lag |
| Repeated frame-processing errors | camera stops with an error state after 50 consecutive failures (visible in UI) |
| Slow WebSocket client | bounded queue drops its oldest messages; publishers never block |
| Missing model | stage disabled, best remaining strategy used; an explicit impossible strategy fails fast at start |
| Bad configuration | rejected by Pydantic at the API with a precise message |

## Scaling notes

* CPU, 4 cores: ~250 ms per photo with person + torso OCR (3 runners); live camera ~7-10 processed fps with 3 runners in frame. Use a GPU (`onnxruntime-gpu`) for multi-camera live timing.
* Photo batches parallelise with `workers` threads per job (ONNX Runtime releases the GIL) and with more worker processes (PostgreSQL).
* Each live camera is a thread in the server process; run several server instances (one per group of cameras) against the same PostgreSQL to spread camera load.
