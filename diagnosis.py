"""Part 4 - Diagnosis logic used by the Streamlit app (kept apart from the UI
so it can be tested): image decoding, feature extraction, prediction and the
local history of analysed images (uploads/)."""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from features import FEATURES
from features_extraction.hsv_extraction import leaf_mask, rust_mask, to_hsv
from load_dataset import IMG_SIZE

# Local folder of analysed images (env variable used by the tests)
UPLOAD_DIR = Path(os.environ.get("POLYSORA_UPLOAD_DIR",
                                 Path(__file__).parent / "uploads"))
HISTORY_NAME = "history.json"


# --------------------------------------------------------------------------
# Image -> features -> prediction
# --------------------------------------------------------------------------
def decode_image(data):
    """Bytes of a .png/.jpg -> BGR image resized like the training images.
    Returns None if the file is not a readable image."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)


def extract_features(img_bgr):
    """Part 1 features of one image, in the order the model expects."""
    return {name: float(func(img_bgr)) for name, func in FEATURES.items()}


def rust_overlay(img_bgr):
    """Copy of the image with the detected rust pixels painted red (RGB)."""
    hsv = to_hsv(img_bgr)
    overlay = img_bgr.copy()
    overlay[rust_mask(hsv, leaf_mask(hsv)) > 0] = (0, 0, 255)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def diagnose(img_bgr, bundle, threshold=0.5):
    """Predict one leaf. bundle = dict saved by train_models.py.
    The leaf is declared sick when P(malade) >= threshold."""
    feats = extract_features(img_bgr)
    x = np.array([[feats[name] for name in bundle["features"]]])
    proba = float(bundle["model"].predict_proba(x)[0, 1])
    return {"malade": proba >= threshold, "proba": proba,
            "threshold": threshold, "features": feats}


# --------------------------------------------------------------------------
# History of analysed images
# --------------------------------------------------------------------------
def image_id(data):
    """Same file -> same id: an image is stored once even if re-uploaded."""
    return hashlib.sha1(data).hexdigest()[:12]


def load_history(upload_dir=UPLOAD_DIR):
    path = Path(upload_dir) / HISTORY_NAME
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_history(entries, upload_dir):
    path = Path(upload_dir) / HISTORY_NAME
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def save_to_history(data, filename, result, upload_dir=UPLOAD_DIR):
    """Copy the image into uploads/ and record its diagnosis (newest first).
    Returns the history entry (the existing one if already analysed)."""
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(exist_ok=True)
    entries = load_history(upload_dir)
    uid = image_id(data)
    for entry in entries:
        if entry["id"] == uid:
            return entry

    ext = Path(filename).suffix.lower() or ".png"
    stored = f"{uid}{ext}"
    (upload_dir / stored).write_bytes(data)
    entry = {"id": uid, "file": stored, "original_name": filename,
             "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
             "malade": bool(result["malade"]), "proba": result["proba"],
             "threshold": result["threshold"], "features": result["features"]}
    _write_history([entry, *entries], upload_dir)
    return entry


def clear_history(upload_dir=UPLOAD_DIR):
    """Delete the stored images and the history file."""
    upload_dir = Path(upload_dir)
    for entry in load_history(upload_dir):
        (upload_dir / entry["file"]).unlink(missing_ok=True)
    (upload_dir / HISTORY_NAME).unlink(missing_ok=True)
