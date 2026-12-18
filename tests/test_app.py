"""Tests for Part 4: diagnosis logic and the Streamlit app (AppTest).

Uses two images from dataset/ when available; uploads go to a temp folder."""
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SICK = ROOT / "dataset" / "malades" / "Corn_Common_Rust (1).jpg"
HEALTHY = ROOT / "dataset" / "saines" / "Corn_Health (10).jpg"
needs_dataset = pytest.mark.skipif(not (SICK.exists() and HEALTHY.exists()),
                                   reason="dataset/ not downloaded")


@pytest.fixture
def diag(tmp_path, monkeypatch):
    """diagnosis module writing its history in a temporary folder."""
    monkeypatch.setenv("POLYSORA_UPLOAD_DIR", str(tmp_path))
    import diagnosis
    return importlib.reload(diagnosis)


@pytest.fixture
def bundle():
    import pickle
    with open(ROOT / "models" / "model.pkl", "rb") as f:
        return pickle.load(f)


def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


def test_unreadable_file(diag):
    assert diag.decode_image(b"not an image") is None


def test_history_save_dedup_and_clear(diag, tmp_path):
    data = png_bytes(np.full((50, 80, 3), 120, np.uint8))
    result = {"malade": True, "proba": 0.9, "threshold": 0.5,
              "features": {"pct_rouille": 0.1}}
    diag.save_to_history(data, "a.png", result)
    diag.save_to_history(data, "a.png", result)            # same image again
    history = diag.load_history()
    assert len(history) == 1 and history[0]["malade"] is True
    assert (tmp_path / history[0]["file"]).exists()
    diag.clear_history()
    assert diag.load_history() == [] and not list(tmp_path.iterdir())


@needs_dataset
def test_model_predictions_on_dataset_images(diag, bundle):
    sick = diag.diagnose(diag.decode_image(SICK.read_bytes()), bundle)
    healthy = diag.diagnose(diag.decode_image(HEALTHY.read_bytes()), bundle)
    assert sick["malade"] and not healthy["malade"]
    assert set(sick["features"]) == set(bundle["features"])


@needs_dataset
def test_streamlit_app_upload_and_gallery(diag, tmp_path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert "Aucune image" in at.info[0].value                 # empty gallery

    # Upload a sick leaf: red alert + stored in the history
    at.file_uploader[0].set_value((SICK.name, SICK.read_bytes(), "image/jpeg"))
    at.run()
    assert not at.exception
    assert "ATTENTION : Feuille Malade" in at.error[0].value

    # Upload a healthy leaf: green message, gallery now holds 2 images
    at.file_uploader[0].set_value((HEALTHY.name, HEALTHY.read_bytes(), "image/jpeg"))
    at.run()
    assert "Feuille Saine" in at.success[0].value
    history = diag.load_history()
    assert [e["malade"] for e in history] == [False, True]   # newest first
    assert len(list(tmp_path.glob("*.jpg"))) == 2
