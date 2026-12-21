"""YOLO object detection on ONNX Runtime (no torch needed at runtime).

Supports the two common export layouts:

* Ultralytics YOLOv8/11: output ``(1, 4 + nc, N)``, boxes cx,cy,w,h, no objectness
* YOLOv5/v7 style:       output ``(1, N, 5 + nc)``, with objectness

Also accepts ``.pt`` checkpoints when the optional ``ultralytics`` package is
installed (slower start, needs torch).  Thread-safe: ONNX Runtime sessions may
be shared by threads, all per-call state is local.
"""

from __future__ import annotations

import ast
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .types import Detection

log = logging.getLogger(__name__)


class Detector(Protocol):
    names: dict[int, str]

    def detect(
        self, image: np.ndarray, conf: float, iou: float, classes: Sequence[int] | None = None
    ) -> list[tuple[Detection, int]]: ...


def letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to ``size`` (h, w)."""
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp) if (nh, nw) != (h, w) else img
    pad_y, pad_x = (th - nh) / 2, (tw - nw) / 2
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if out.shape[0] != th or out.shape[1] != tw:  # rounding guard
        out = cv2.resize(out, (tw, th))
    return out, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS on xyxy boxes, returns kept indices sorted by score."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def _parse_names(meta: dict[str, str]) -> dict[int, str]:
    raw = meta.get("names")
    if not raw:
        return {}
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, dict):
            return {int(k): str(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return {i: str(v) for i, v in enumerate(val)}
    except (ValueError, SyntaxError):
        log.warning("could not parse class names from model metadata")
    return {}


def _session(path: Path, providers: Sequence[str], threads: int):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=chosen)
    log.info("loaded %s on %s", path.name, sess.get_providers()[0])
    return sess


class OnnxYolo:
    def __init__(
        self,
        path: Path,
        input_size: int = 640,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int = 0,
    ) -> None:
        self.path = Path(path)
        self.session = _session(self.path, providers, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        shape = inp.shape  # [b, 3, h, w] possibly symbolic
        h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else input_size
        w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else input_size
        self.input_hw = (int(h), int(w))
        self.names = _parse_names(self.session.get_modelmeta().custom_metadata_map or {})

    def detect(
        self,
        image: np.ndarray,
        conf: float,
        iou: float,
        classes: Sequence[int] | None = None,
    ) -> list[tuple[Detection, int]]:
        if image is None or image.size == 0 or image.ndim != 3:
            return []
        h0, w0 = image.shape[:2]
        lb, r, (px, py) = letterbox(image, self.input_hw)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=self.input_dtype) / self.input_dtype(255.0)
        out = self.session.run(None, {self.input_name: blob})[0]
        pred = np.asarray(out, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        boxes, scores, cls = self._decode(pred, conf)
        if classes is not None and len(cls):
            m = np.isin(cls, np.asarray(list(classes)))
            boxes, scores, cls = boxes[m], scores[m], cls[m]
        if not len(boxes):
            return []
        # class-aware NMS via coordinate offset trick
        offs = cls[:, None].astype(np.float32) * 7680.0
        keep = nms(boxes + offs, scores, iou)
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)
        res = []
        for b, s, c in zip(boxes, scores, cls):
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            label = self.names.get(int(c), str(int(c)))
            res.append((Detection(tuple(float(v) for v in b), float(s), label), int(c)))
        return res

    @staticmethod
    def _decode(pred: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if pred.ndim != 2:
            raise ValueError(f"unexpected YOLO output shape {pred.shape}")
        # Ultralytics v8/11 layout is (4+nc, N) with N >> 4+nc
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 4 + 1000:
            pred = pred.T
            xywh, cls_scores = pred[:, :4], pred[:, 4:]
            obj = None
        else:  # (N, 5+nc) with objectness
            xywh, obj, cls_scores = pred[:, :4], pred[:, 4], pred[:, 5:]
        if cls_scores.shape[1] == 0:
            cls_ids = np.zeros(len(pred), dtype=np.int64)
            scores = obj if obj is not None else np.ones(len(pred), np.float32)
        else:
            cls_ids = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(pred)), cls_ids]
            if obj is not None:
                scores = scores * obj
        m = scores >= conf
        xywh, scores, cls_ids = xywh[m], scores[m], cls_ids[m]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
        return boxes.astype(np.float32), scores.astype(np.float32), cls_ids.astype(np.int64)


class UltralyticsYolo:
    """Fallback for ``.pt`` checkpoints (requires ``pip install ultralytics``)."""

    def __init__(self, path: Path, input_size: int = 640, device: str | None = None) -> None:
        from ultralytics import YOLO  # optional dependency

        self.model = YOLO(str(path))
        self.input_size = input_size
        self.device = device
        self.names = {int(k): str(v) for k, v in (self.model.names or {}).items()}
        self._lock = threading.Lock()  # ultralytics predictor is not thread-safe

    def detect(self, image, conf, iou, classes=None):
        with self._lock:
            res = self.model.predict(
                image, conf=conf, iou=iou, imgsz=self.input_size, classes=classes,
                verbose=False, device=self.device,
            )[0]
        out = []
        if res.boxes is None:
            return out
        for b, s, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            out.append((Detection(tuple(float(v) for v in b), float(s), self.names.get(int(c), str(int(c)))), int(c)))
        return out


def load_detector(
    path: Path | None, input_size: int, providers: Sequence[str], threads: int = 0
) -> Detector | None:
    """Load a detector, returning None (with a log line) if unavailable."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        # allow "model.onnx" configured while only "model.pt" exists and vice versa
        for alt in (path.with_suffix(".onnx"), path.with_suffix(".pt")):
            if alt.is_file():
                path = alt
                break
        else:
            log.info("model not found, stage disabled: %s", path)
            return None
    try:
        if path.suffix.lower() == ".onnx":
            return OnnxYolo(path, input_size=input_size, providers=providers, threads=threads)
        if path.suffix.lower() == ".pt":
            return UltralyticsYolo(path, input_size=input_size)
    except ImportError:
        log.error("%s needs the optional 'ultralytics' package; export it to ONNX instead", path)
        return None
    except Exception:  # corrupt model must not take the service down
        log.exception("failed to load model %s", path)
        return None
    log.error("unsupported model format: %s", path)
    return None
