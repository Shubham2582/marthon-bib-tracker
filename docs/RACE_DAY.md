# Race-day guide

## Before the event
1. **Create the event** and import the **start list** CSV. This is the single biggest accuracy gain: near-miss reads snap to registered bibs, and letter/digit ambiguities resolve.
2. If bibs follow a strict format, set it in *Settings*, e.g. `{"bib": {"pattern": "^\\d{4}$", "allow_letters": false}}`.
3. Add checkpoints (e.g. `10K`) for split times. "Finish" exists by default.
4. Rehearse: record 1-2 minutes at each camera position, run it as a **video job** with the line drawn, and check the results.

## Camera placement
* Face the runners (bibs are on the chest), 10-25 m before the line, slightly elevated (2-4 m) so bibs are not hidden in packs.
* Bib digits should be **≥ 25 px tall** in the image. Zoom in rather than out; 1080p is plenty when framed well.
* Shutter speed of 1/500 s or faster (motion blur is the main error source). Avoid backlight; add light at dusk.
* Use one camera per lane group on wide courses.

## Camera setup in BibTrack
1. Add the camera with its stream URL (e.g. `rtsp://user:pass@10.0.0.20:554/stream1`). Use the main stream, not the sub-stream.
2. On the camera page, press **Grab frame** and draw the **timing line** across the full course width at the physical line. Choose the **direction** (the yellow arrow shows the counted direction).
3. Optional: draw a **region of interest** to exclude spectators and screens, and add **ground calibration** (4+ points with known metres) for positions and speeds.
4. Set **max processing fps** (8-15) and the **clock offset** if the camera's clock must align with official time (NTP on the server is assumed).
5. Start the camera and walk across the line with a test bib.

## During the race
* Press **Fire gun** at the start (or enter the exact gun time).
* Watch **Live results**. Process the **Review** queue continuously: verify, correct or reject uncertain and unidentified passages, and add manual entries if needed.
* Results update live (WebSocket); export CSV at any time.

## Troubleshooting
| Symptom | Check |
|---|---|
| Camera `reconnecting` | URL/credentials, network, camera's stream limit; try the URL in VLC |
| Low processing fps | lower *max fps*, use a GPU image, reduce resolution on the camera |
| Many unidentified passages | bibs too small/blurred → zoom, faster shutter, better angle |
| Wrong bibs | import the start list; tighten the bib pattern; enable `start_list_only` |
| Duplicates | ID switches are de-duplicated within `timing.dedupe_seconds` (default 30 s) |
| Runners not timed | line must span the course; direction correct; feet must be visible crossing it |
