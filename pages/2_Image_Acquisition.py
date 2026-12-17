"""Page 2: Image Acquisition (Upload Single/Multiple & Dataset Selection)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.image_utils import (
    bgr_to_rgb,
    get_active_record,
    init_session_state,
    list_sample_images,
    load_bytes_into_session,
    load_file_into_session,
)
from utils.validators import ImageValidationError
from utils.visualizations import render_page_header

st.set_page_config(page_title="Image Acquisition · VisionLab AI", layout="wide")
init_session_state()

render_page_header(
    "2. Image Acquisition & Validation",
    "Upload single or multiple images (JPG, JPEG, PNG, BMP, TIFF) with binary header verification, or select from dataset samples.",
)

tab_upload, tab_dataset = st.tabs(["Upload Images", "Select from Dataset"])

with tab_upload:
    uploaded_files = st.file_uploader(
        "Upload one or more image files",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Validate & Load Uploaded Images", type="primary"):
        loaded_count = 0
        for uf in uploaded_files:
            try:
                rec = load_bytes_into_session(uf.getvalue(), uf.name, source="user_upload")
                loaded_count += 1
                st.success(
                    f"Validated `{rec['filename']}`: {rec['format']} ({rec['mode']}), "
                    f"{rec['width']}x{rec['height']} px, {rec['channels']} ch, {rec['file_size_kb']} KB"
                )
            except ImageValidationError as exc:
                st.error(f"Rejected `{uf.name}`: {exc}")
        if loaded_count:
            st.info(f"Loaded {loaded_count} validated image(s) into the active session.")

with tab_dataset:
    samples = list_sample_images()
    if samples:
        chosen_name = st.selectbox("Choose dataset sample", [s["filename"] for s in samples])
        chosen = next(s for s in samples if s["filename"] == chosen_name)
        if st.button("Load Dataset Sample as Active Image", type="primary"):
            rec = load_file_into_session(chosen["path"], chosen["filename"], source="dataset_sample")
            st.success(f"Loaded dataset sample `{rec['filename']}` ({rec['width']}x{rec['height']}).")

st.markdown("---")
st.subheader("Active Workspace Image & Session Registry")
active = get_active_record()
if active:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.image(bgr_to_rgb(active["bgr"]), caption=f"Active: {active['filename']}", width='stretch')
    with c2:
        meta_df = pd.DataFrame([
            {"Property": "Filename", "Value": active["filename"]},
            {"Property": "Format & Mode", "Value": f"{active['format']} ({active['mode']})"},
            {"Property": "Original Dimensions", "Value": f"{active['width']} x {active['height']} px"},
            {"Property": "Working Dimensions", "Value": f"{active['working_width']} x {active['working_height']} px"},
            {"Property": "Channels", "Value": str(active["channels"])},
            {"Property": "File Size", "Value": f"{active['file_size_kb']} KB ({active['file_size_mb']} MB)"},
            {"Property": "Aspect Ratio", "Value": str(active["aspect_ratio"])},
            {"Property": "Source", "Value": active["source"]},
        ])
        st.dataframe(meta_df, width='stretch', hide_index=True)

reg = st.session_state["images_registry"]
if reg:
    st.markdown("**All Images in Current Session**")
    reg_df = pd.DataFrame([
        {
            "ID": iid,
            "Filename": r["filename"],
            "Format": r["format"],
            "Dimensions": f"{r['width']}x{r['height']}",
            "Channels": r["channels"],
            "Size (KB)": r["file_size_kb"],
            "Source": r["source"],
        }
        for iid, r in reg.items()
    ])
    st.dataframe(reg_df, width='stretch', hide_index=True)
