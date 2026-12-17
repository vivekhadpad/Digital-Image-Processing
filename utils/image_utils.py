"""Cloud-safe paths, image format conversions, and Streamlit session state helpers."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from utils.validators import validate_and_decode_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

for _d in (SAMPLES_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR uint8 image to RGB uint8 for Streamlit display."""
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_png_bytes(bgr: np.ndarray) -> bytes:
    """Encode BGR ndarray to lossless PNG bytes for download buttons."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return buf.tobytes()


def resize_for_working(bgr: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """Downscale oversized images cleanly for responsive cloud processing while keeping aspect ratio."""
    h, w = bgr.shape[:2]
    if max(h, w) <= max_dim:
        return bgr
    scale = max_dim / float(max(h, w))
    return cv2.resize(
        bgr,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def get_dataset_source_dir() -> str:
    """Return full local Dataset/ if available and non-empty, else cloud-bundled samples/."""
    if os.path.isdir(DATASET_DIR) and any(
        f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
        for f in os.listdir(DATASET_DIR)
    ):
        return DATASET_DIR
    return SAMPLES_DIR


def list_sample_images(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """List curated dataset sample files (cloud-compatible)."""
    target_dir = SAMPLES_DIR if os.path.isdir(SAMPLES_DIR) and os.listdir(SAMPLES_DIR) else get_dataset_source_dir()
    files = sorted(
        f for f in os.listdir(target_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    )
    if limit is not None:
        files = files[:limit]
    return [
        {
            "filename": f,
            "path": os.path.join(target_dir, f),
            "size_kb": round(os.path.getsize(os.path.join(target_dir, f)) / 1024.0, 2),
        }
        for f in files
    ]


def init_session_state() -> None:
    """Initialize shared Streamlit session state keys once across all pages."""
    defaults = {
        "images_registry": {},
        "active_image_id": None,
        "processing_history": [],
        "latest_result": None,
        "extracted_features": {},
        "ml_results": None,
        "ml_predictions": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-load the first curated sample once on first visit so pages are immediately testable
    if st.session_state["active_image_id"] is None and not st.session_state.get("_autoload_attempted"):
        st.session_state["_autoload_attempted"] = True
        samples = list_sample_images(limit=1)
        if samples:
            try:
                load_file_into_session(samples[0]["path"], samples[0]["filename"], source="dataset_sample")
            except Exception:
                pass


def load_bytes_into_session(raw_bytes: bytes, filename: str, source: str = "upload") -> Dict[str, Any]:
    """Validate uploaded/selected bytes, register in session_state, and set active."""
    if "images_registry" not in st.session_state:
        st.session_state["images_registry"] = {}
    bgr, meta = validate_and_decode_image(raw_bytes, filename)
    work_bgr = resize_for_working(bgr, max_dim=1280)
    image_id = uuid.uuid4().hex[:10]

    record = {
        "image_id": image_id,
        "source": source,
        "bgr": work_bgr,
        "original_bgr": bgr,
        "working_width": int(work_bgr.shape[1]),
        "working_height": int(work_bgr.shape[0]),
        "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **meta,
    }
    st.session_state["images_registry"][image_id] = record
    st.session_state["active_image_id"] = image_id
    return record


def load_file_into_session(path: str, filename: str, source: str = "dataset_sample") -> Dict[str, Any]:
    """Read an existing disk image without altering it and load into session_state."""
    with open(path, "rb") as fp:
        raw_bytes = fp.read()
    return load_bytes_into_session(raw_bytes, filename, source=source)


def get_active_record() -> Optional[Dict[str, Any]]:
    """Return the active image record dictionary, or None."""
    init_session_state()
    iid = st.session_state.get("active_image_id")
    if iid and iid in st.session_state["images_registry"]:
        return st.session_state["images_registry"][iid]
    return None


def require_active_record(page_label: str = "this module") -> Dict[str, Any]:
    """Return active image record or stop page cleanly with a helpful selector."""
    init_session_state()
    reg = st.session_state["images_registry"]
    if not reg:
        st.warning(f"No image is loaded yet. Upload an image in **Image Acquisition** or choose a dataset sample to run {page_label}.")
        st.stop()

    with st.sidebar:
        st.markdown("---")
        st.markdown("**Active Workspace Image**")
        ids = list(reg.keys())
        labels = {i: f"{reg[i]['filename']} ({reg[i]['width']}x{reg[i]['height']})" for i in ids}
        current = st.session_state["active_image_id"]
        idx = ids.index(current) if current in ids else 0
        chosen = st.selectbox("Select image", ids, index=idx, format_func=lambda x: labels[x], key=f"sidebar_img_{page_label}")
        st.session_state["active_image_id"] = chosen

    rec = reg[st.session_state["active_image_id"]]
    with st.sidebar:
        st.caption(f"Format: `{rec['format']}` · Channels: `{rec['channels']}` · Size: `{rec['file_size_kb']} KB`")
    return rec


def record_processing_run(
    image_record: Dict[str, Any],
    module_name: str,
    algorithm_name: str,
    parameters: Dict[str, Any],
    processed_bgr: np.ndarray,
    metrics: Dict[str, Any],
    explanation: str = "",
) -> Dict[str, Any]:
    """Store processed result and metrics in session history and save PNG in outputs/."""
    init_session_state()
    run_id = uuid.uuid4().hex[:8]
    out_fname = f"{image_record['image_id']}_{run_id}.png"
    out_path = os.path.join(OUTPUTS_DIR, out_fname)
    cv2.imwrite(out_path, processed_bgr)

    entry = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_id": image_record["image_id"],
        "filename": image_record["filename"],
        "module": module_name,
        "algorithm": algorithm_name,
        "parameters": parameters,
        "explanation": explanation,
        "processed_bgr": processed_bgr,
        "output_path": out_path,
        "metrics": metrics,
    }
    st.session_state["processing_history"].insert(0, entry)
    st.session_state["processing_history"] = st.session_state["processing_history"][:60]
    st.session_state["latest_result"] = entry
    return entry
