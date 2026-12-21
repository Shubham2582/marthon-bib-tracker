# BibTrack: race bib recognition, runner tracking & timing

BibTrack finds runners in photos, video files and live camera streams, reads their bib numbers, follows each runner across frames, and turns that into:

* **Offline batches:** a folder per bib containing every photo that runner appears in (plus `_unidentified/`), with CSV indexes. Ready for photo galleries.
* **Video files:** timed passages at a finish/checkpoint line, ranked results, per-runner trajectories and snapshots.
* **Live streams** (RTSP / RTMP / SRT / HLS / webcam): real-time passages, live rankings with gender/category ranks and splits, a review queue for uncertain reads, and manual corrections.

It runs fully **offline** on a laptop (CPU), on a GPU workstation, or as a scaled deployment (PostgreSQL + N workers). It has a web UI, a REST/WebSocket API and a CLI.

```
photos / videos / RTSP ──► detect runners ──► find bib ──► read text ──► validate ──► track & vote ──► time line crossing ──► results
                           (YOLO, ONNX)      (bib model    (PP-OCR +     (event rules,   (ByteTrack +     (direction-aware,       (ranks, splits,
                                              or torso)     digit YOLO)   start list)     temporal voting)  interpolated)           bib folders)
```

---

## Quick start

### Docker (recommended: everything included, works offline after build)

```bash
docker compose up -d --build          # http://localhost:8000
# GPU:  docker build -f docker/Dockerfile.gpu -t bibtrack:gpu . && docker run --gpus all -p 8000:8000 -v bibtrack-data:/data bibtrack:gpu
```

Drop large photo folders or videos into `./inbox/` and pick them in **Batch Processing → Folder on server**. No upload needed.

### Local install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .                        # runtime: onnxruntime, OpenCV, FastAPI (no PyTorch)
pip install ultralytics && bibtrack models fetch-person   # one-time: person detector -> models/person_detector.onnx
(cd web && npm ci && npm run build)     # web UI
bibtrack serve                          # http://localhost:8000  (API docs: /api/docs)
```

### CLI only (no server, no database)

```bash
# Photos -> bib folders
bibtrack process ./race_photos -o ./sorted --start-list runners.csv

# Finish-line video -> ranked results (line = x1,y1,x2,y2 normalised; direction optional)
bibtrack process finish.mp4 -o ./out --line 0.5,0,0.5,1 --direction negative \
    --clock-start 2026-04-12T08:31:05 --gun-time 2026-04-12T08:30:00 --start-list runners.csv

bibtrack recognize photo.jpg            # JSON of bibs found
```

Output of `process`:

```
out/
  bibs/1234/IMG_0042.jpg        # each photo linked into every bib folder it shows (hardlinks: no extra disk)
  bibs/A2045/...
  bibs/_unidentified/...
  crops/1234/IMG_0042_0.jpg     # the runner crop that was read
  photos.csv  bibs.csv          # photo->bibs and bib->photos indexes
  results.csv tracks.json       # videos: ranked passages, trajectories
  summary.json
```

---

## Using your trained models

Your YOLO bib and digit detectors (`weights/*`, trained with `training/`) plug straight in:

```bash
bibtrack models export path/to/bib_best.pt   --name bib_detector     # -> models/bib_detector.onnx
bibtrack models export path/to/digit_best.pt --name digit_detector   # -> models/digit_detector.onnx
bibtrack models status
```

With no trained models at all, BibTrack still works: it finds runners with the COCO person detector and reads text in the torso window. That handles bib designs your bib model was never trained on. The strategy is picked automatically from what is installed:

| Installed | Strategy | Notes |
|---|---|---|
| bib detector (+ person) | `bib_model` | best on crowded scenes; torso OCR fallback for missed bibs |
| person detector | `person_text` | any bib design, no training needed |
| nothing | `text` | full-frame text detection (close-ups) |

Recognition always uses the PP-OCRv3 text recogniser (bundled, offline). If a digit model is installed, it votes alongside the recogniser.

---

## How the hard cases are handled

| Problem | Handling |
|---|---|
| Any bib pattern (`7`, `21025`, `A2045`, `F-310`, two-line bibs with name/sponsor banners) | General text recogniser plus an event regex. Banners/words are rejected (digit-majority rule; no-digit words only via the start list); the biggest text on the bib is preferred |
| OCR confusions `O/0 I/1 S/5 B/8 Z/2 G/6` | Positional, penalised re-readings; `O123→0123`, but genuine prefixes like `A123` are kept |
| Ambiguous letter/digit bibs (`B907` vs `8907`) | Resolved by the **start list**, using a confusion-aware edit distance; ambiguous matches are refused, never guessed |
| Single-character bibs (CRNN is poorly calibrated on 1–3 chars) | Tiled self-consistency check (`9` → read `99`) |
| Upside-down misclassification (`77777` → `LLLLL`) | Upright reading preferred; 180° only when clearly better |
| Blur, low light, JPEG artefacts, small bibs | Adaptive upscaling, CLAHE + sharpening retry, quality-weighted evidence |
| One bad frame | Per-runner **temporal voting**: a bib is *confirmed* only with enough votes, weight and majority; sticky against brief misreads |
| Occlusion / dropped stream frames split a runner's track | **Crossing inferred across the track break** (same confirmed bib, other side of the line, within `stitch_seconds`) |
| Runners going the wrong way, spectators | Direction-aware line; optional region-of-interest polygon |
| Same runner seen twice (ID switch, second camera) | Passage de-duplication window keeps the earliest time; laps supported |
| Unreadable bib crossing the line | Recorded as an **unidentified passage** for the review queue |
| Unstable network camera | Latest-frame reader (no backlog drift), auto-reconnect with backoff, health metrics |

---

## Web UI

* **Dashboard:** engine status (models, CPU/GPU), live cameras, recent jobs.
* **Events & timing:** gun time ("Fire gun"), checkpoints/splits, start list CSV import (flexible headers, wave starts), cameras, **live results** (WebSocket, category filter, CSV export), **review queue** (snapshots; verify / correct / reject; manual entries), and runner lookup (passages + tracked sightings with trajectories and speed).
* **Camera page:** probe the source, then draw the **timing line**, **direction**, **ROI** and **ground calibration** (≥4 points → positions in metres and speed). Live view shows the MJPEG overlay, per-track bib/confidence/coordinates, FPS and latency.
* **Batch processing:** drag-and-drop uploads (zip supported) or server folders, progress, a bib gallery, video timing and tracks, and a zip download.
* **Quick test:** recognise a single image to validate placement and settings.

---

## Configuration

* Process settings: environment variables `BIBTRACK_*` (see `bibtracker/config.py::Settings`), e.g. `BIBTRACK_DATA_DIR`, `BIBTRACK_DATABASE_URL`, `BIBTRACK_API_KEY`, `BIBTRACK_WORKER_CONCURRENCY`, `BIBTRACK_ALLOWED_INPUT_ROOTS`.
* Recognition/tracking/timing defaults: [`config/pipeline.yaml`](config/pipeline.yaml). Every event, camera and job can override any subset, e.g. for an event with 3–5 digit bibs only:

```json
{"bib": {"pattern": "^\\d{3,5}$", "allow_letters": false, "start_list_only": true}}
```

---

## Scaling & operations

* **Single box:** `bibtrack serve` runs the API, UI, live cameras and an embedded job worker on SQLite.
* **Scale-out:** `docker compose --profile scale up -d --scale worker=3` runs PostgreSQL and N `bibtrack worker` processes. Jobs are claimed with database leases and heartbeats, so a crashed worker's job is re-queued and photo batches **resume** where they stopped.
* **GPU:** `onnxruntime-gpu` (see `docker/Dockerfile.gpu`). The same models and code run on CPU or GPU.
* **Security:** optional API key, server-side inputs restricted to allowed roots, zip-slip and traversal protection, safe folder names, upload size limits.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [docs/RACE_DAY.md](docs/RACE_DAY.md) for camera placement, time sync and troubleshooting.

---

## Development

```bash
pip install -e ".[dev]" && pytest          # 73 tests: unit, pipeline, job queue, API, live stream, security
ruff check bibtracker tests
(cd web && npm run dev)                    # UI on :5173 proxying the API on :8000
```

The end-to-end tests use synthetic race imagery (rendered bibs on real people, a moving camera, occlusions). Before an event, validate on footage from your own cameras and bibs with **Quick test** and a short rehearsal video.

## Training (original models)

`training/` holds the dataset preparation (RBNR `.mat` → YOLO, SVHN digits) and the YOLO11 training scripts (`config/training.yaml`); `weights/` has the training curves. Reported validation metrics: bib detection mAP@0.5 = 0.907, digit detection mAP@0.5 = 0.867 (see `bibtraininglog.md`). Export trained weights with `bibtrack models export`.

## Acknowledgments

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) · [ByteTrack](https://github.com/ifzhang/ByteTrack) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / [RapidOCR](https://github.com/RapidAI/RapidOCR) · RBNR and SVHN datasets.
