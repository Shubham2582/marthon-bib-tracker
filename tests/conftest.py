from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))

MODELS = ROOT / "models"
HAS_PERSON = (MODELS / "person_detector.onnx").is_file()

needs_person_model = pytest.mark.skipif(
    not HAS_PERSON, reason="models/person_detector.onnx not installed (run: bibtrack models fetch-person)"
)


@pytest.fixture(scope="session")
def text_engine():
    from bibtracker.vision.ocr import TextEngine

    return TextEngine()


@pytest.fixture(scope="session")
def scratch(tmp_path_factory):
    return tmp_path_factory.mktemp("bt")


@pytest.fixture(scope="session")
def pan_video(scratch):
    from synth import panning_video

    return panning_video(scratch / "pan.mp4")


@pytest.fixture()
def settings(tmp_path):
    from bibtracker.config import Settings

    s = Settings(data_dir=tmp_path / "var", models_dir=MODELS, run_embedded_worker=False, job_lease_seconds=30)
    s.ensure_dirs()
    return s
