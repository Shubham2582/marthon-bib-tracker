# syntax=docker/dockerfile:1.6
# BibTrack - CPU image (works offline once built: all models are baked in).
#   docker build -t bibtrack .
#   docker run -p 8000:8000 -v bibtrack-data:/data bibtrack

# ---- 1. web UI -------------------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---- 2. models: export the COCO person detector to ONNX (build-time only) --
FROM python:3.12-slim AS models
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "ultralytics>=8.3" onnx onnxslim --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /m
# Optional: put your own trained bib_detector.pt / digit_detector.pt in ./models
COPY models/ ./user/
COPY docker/export_models.py ./
RUN python export_models.py

# ---- 3. runtime ------------------------------------------------------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    BIBTRACK_DATA_DIR=/data BIBTRACK_MODELS_DIR=/opt/bibtrack/models
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg curl tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home /data bibtrack
WORKDIR /opt/bibtrack
COPY pyproject.toml README.md ./
COPY bibtracker/ ./bibtracker/
COPY config/ ./config/
RUN pip install --no-cache-dir ".[postgres]"
COPY --from=web /web/dist ./web/dist
COPY --from=models /m/out/ ./models/
RUN mkdir -p /data && chown bibtrack /data
USER bibtrack
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fsS http://localhost:8000/api/health || exit 1
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bibtrack", "serve"]
