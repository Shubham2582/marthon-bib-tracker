# Models

Put model files here (or point `BIBTRACK_MODELS_DIR` elsewhere). All are optional;
BibTrack picks the best strategy for what is installed.

| File | What | How to get it |
|---|---|---|
| `person_detector.onnx` | COCO person detector (YOLO11n) | `bibtrack models fetch-person` (one-time, needs `pip install ultralytics`) — Docker images include it |
| `bib_detector.onnx` | your trained bib detector | `bibtrack models export weights/bib_detection/weights/best.pt --name bib_detector` |
| `digit_detector.onnx` | your trained digit detector | `bibtrack models export weights/digit_detection/weights/best.pt --name digit_detector` |

`.pt` files also work directly if `ultralytics` is installed, but ONNX is
faster to load, needs no PyTorch, and runs on CPU or GPU (onnxruntime-gpu).
The text OCR models (PP-OCRv3) ship inside the `rapidocr-onnxruntime` wheel.
