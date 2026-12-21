"""Build-time model preparation: copy/export user models, fetch the person detector."""
from pathlib import Path
import shutil
from ultralytics import YOLO
out = Path("/m/out"); out.mkdir()
for name, size in (("bib_detector", 640), ("digit_detector", 320), ("person_detector", 640)):
    onnx, pt = Path(f"/m/user/{name}.onnx"), Path(f"/m/user/{name}.pt")
    if onnx.exists():
        shutil.copy(onnx, out / onnx.name)
    elif pt.exists():
        shutil.copy(YOLO(str(pt)).export(format="onnx", imgsz=size, simplify=True, opset=17), out / f"{name}.onnx")
if not (out / "person_detector.onnx").exists():
    shutil.copy(YOLO("yolo11n.pt").export(format="onnx", imgsz=640, simplify=True, opset=17), out / "person_detector.onnx")
print(sorted(p.name for p in out.iterdir()))
