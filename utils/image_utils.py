# Helper functions for project paths, image conversion, and Streamlit session state

import os
import time
import uuid
import cv2
import streamlit as st
from utils.validators import validate_and_decode_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

for folder in (SAMPLES_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR):
    os.makedirs(folder, exist_ok=True)


def bgr_to_rgb(bgr):
    # OpenCV loads images as BGR, while Streamlit expects RGB
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_png_bytes(bgr):
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Could not encode image to PNG.")
    return buf.tobytes()


def resize_for_working(bgr, max_dim=1280):
    # Shrink very large images so web processing stays fast
    h, w = bgr.shape[:2]
    if max(h, w) <= max_dim:
        return bgr
    scale = max_dim / float(max(h, w))
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def get_dataset_source_dir():
    # Use local Dataset/ if present, otherwise use cloud samples/
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    if os.path.isdir(DATASET_DIR):
        for fname in os.listdir(DATASET_DIR):
            if fname.lower().endswith(valid_exts):
                return DATASET_DIR
    return SAMPLES_DIR


def list_sample_images(limit=None):
    target_dir = SAMPLES_DIR
    if not os.path.isdir(SAMPLES_DIR) or not os.listdir(SAMPLES_DIR):
        target_dir = get_dataset_source_dir()

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = []
    for fname in sorted(os.listdir(target_dir)):
        if fname.lower().endswith(valid_exts):
            files.append(fname)

    if limit is not None:
        files = files[:limit]

    result = []
    for fname in files:
        fpath = os.path.join(target_dir, fname)
        size_kb = round(os.path.getsize(fpath) / 1024.0, 2)
        result.append({"filename": fname, "path": fpath, "size_kb": size_kb})
    return result


def init_session_state():
    # Create default keys in session_state once
    if "images_registry" not in st.session_state:
        st.session_state["images_registry"] = {}
    if "active_image_id" not in st.session_state:
        st.session_state["active_image_id"] = None
    if "processing_history" not in st.session_state:
        st.session_state["processing_history"] = []
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "extracted_features" not in st.session_state:
        st.session_state["extracted_features"] = {}
    if "ml_results" not in st.session_state:
        st.session_state["ml_results"] = None
    if "ml_predictions" not in st.session_state:
        st.session_state["ml_predictions"] = {}

    # Load the first sample image automatically on first visit
    if st.session_state["active_image_id"] is None and not st.session_state.get("_autoload_attempted"):
        st.session_state["_autoload_attempted"] = True
        samples = list_sample_images(limit=1)
        if samples:
            try:
                load_file_into_session(samples[0]["path"], samples[0]["filename"], source="dataset_sample")
            except Exception:
                pass


def load_bytes_into_session(raw_bytes, filename, source="upload"):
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
    }
    record.update(meta)

    st.session_state["images_registry"][image_id] = record
    st.session_state["active_image_id"] = image_id
    return record


def load_file_into_session(path, filename, source="dataset_sample"):
    with open(path, "rb") as fp:
        raw_bytes = fp.read()
    return load_bytes_into_session(raw_bytes, filename, source=source)


def get_active_record():
    init_session_state()
    iid = st.session_state.get("active_image_id")
    if iid and iid in st.session_state["images_registry"]:
        return st.session_state["images_registry"][iid]
    return None


def require_active_record(page_label="this module"):
    init_session_state()
    reg = st.session_state["images_registry"]
    if not reg:
        st.warning(f"No image loaded yet. Please upload an image in Image Acquisition to use {page_label}.")
        st.stop()

    with st.sidebar:
        st.markdown("---")
        st.markdown("**Active Workspace Image**")
        ids = list(reg.keys())
        labels = {}
        for iid in ids:
            r = reg[iid]
            labels[iid] = f"{r['filename']} ({r['width']}x{r['height']})"

        current = st.session_state["active_image_id"]
        idx = ids.index(current) if current in ids else 0
        chosen = st.selectbox("Select image", ids, index=idx, format_func=lambda x: labels[x], key=f"sidebar_img_{page_label}")
        st.session_state["active_image_id"] = chosen

    rec = reg[st.session_state["active_image_id"]]
    with st.sidebar:
        st.caption(f"Format: `{rec['format']}` · Channels: `{rec['channels']}` · Size: `{rec['file_size_kb']} KB`")
    return rec


def record_processing_run(image_record, module_name, algorithm_name, parameters, processed_bgr, metrics, explanation=""):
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
