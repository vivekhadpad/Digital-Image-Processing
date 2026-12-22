# Image Acquisition & Session Manager

import pandas as pd
import streamlit as st
from utils.image_utils import (
    bgr_to_rgb,
    get_active_record,
    init_session_state,
    list_sample_images,
    load_bytes_into_session,
    load_file_into_session,
    reset_pipeline,
)
from utils.validators import ImageValidationError
from utils.visualizations import render_page_header

init_session_state()
active = get_active_record()

render_page_header(
    "Image Acquisition",
    "Upload JPG, JPEG, PNG, BMP, or TIFF images with binary header checks, or pick from the local dataset.",
    rec=active,
)

left_col, right_col = st.columns([1.05, 1.4])

with left_col:
    tab_up, tab_ds = st.tabs(["Upload Files", "From Dataset"])
    with tab_up:
        uploaded_files = st.file_uploader(
            "Select image files",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Load Uploaded Files", type="primary", width="stretch"):
            loaded = 0
            for uf in uploaded_files:
                try:
                    rec = load_bytes_into_session(uf.getvalue(), uf.name, source="upload")
                    loaded += 1
                    st.success(f"{rec['filename']} ({rec['width']}x{rec['height']}, {rec['format']})")
                except ImageValidationError as err:
                    st.error(f"{uf.name}: {err}")
            if loaded > 0:
                st.rerun()

    with tab_ds:
        samples = list_sample_images()
        if samples:
            names = [s["filename"] for s in samples]
            chosen_name = st.selectbox("Choose image", names)
            chosen = next(s for s in samples if s["filename"] == chosen_name)
            if st.button("Load Image", type="primary", width="stretch"):
                load_file_into_session(chosen["path"], chosen["filename"], source="dataset")
                st.rerun()

    if active and active.get("pipeline_steps"):
        if st.button("Reset Active Image to Original", width="stretch"):
            reset_pipeline(active)
            st.rerun()

with right_col:
    if active:
        st.image(bgr_to_rgb(active["bgr"]), caption=f"Active: {active['filename']}", width="stretch")
        meta_rows = [
            {"Field": "Format / Mode", "Value": f"{active['format']} ({active['mode']})"},
            {"Field": "Original Dimensions", "Value": f"{active['width']} x {active['height']} px ({active['megapixels']} MP)"},
            {"Field": "Working Canvas", "Value": f"{active['working_width']} x {active['working_height']} px"},
            {"Field": "Channels / Size", "Value": f"{active['channels']} ch · {active['file_size_kb']} KB"},
            {"Field": "Pipeline Steps", "Value": " -> ".join(active.get("pipeline_steps", [])) or "None (Original)"},
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

reg = st.session_state["images_registry"]
if len(reg) > 1:
    st.subheader("Session Images")
    reg_rows = []
    for iid, r in reg.items():
        reg_rows.append({
            "ID": iid,
            "Filename": r["filename"],
            "Format": r["format"],
            "Size": f"{r['width']}x{r['height']}",
            "KB": r["file_size_kb"],
            "Steps": len(r.get("pipeline_steps", [])),
        })
    st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)
