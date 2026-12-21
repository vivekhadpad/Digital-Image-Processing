# Page 2: Image Acquisition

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

st.set_page_config(page_title="Image Acquisition", layout="wide")
init_session_state()

render_page_header(
    "2. Image Acquisition & Validation",
    "Upload single or multiple images (JPG, JPEG, PNG, BMP, TIFF) or load a sample from the dataset.",
)

tab_upload, tab_dataset = st.tabs(["Upload Images", "Select from Dataset"])

with tab_upload:
    uploaded_files = st.file_uploader(
        "Choose one or more image files",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Validate & Load Files", type="primary"):
        loaded_count = 0
        for uf in uploaded_files:
            try:
                rec = load_bytes_into_session(uf.getvalue(), uf.name, source="user_upload")
                loaded_count += 1
                st.success(
                    f"Loaded `{rec['filename']}`: {rec['format']} ({rec['mode']}), "
                    f"{rec['width']}x{rec['height']} px, {rec['channels']} ch, {rec['file_size_kb']} KB"
                )
            except ImageValidationError as err:
                st.error(f"Rejected `{uf.name}`: {err}")
        if loaded_count > 0:
            st.info(f"Loaded {loaded_count} valid image(s).")

with tab_dataset:
    samples = list_sample_images()
    if samples:
        names = [s["filename"] for s in samples]
        chosen_name = st.selectbox("Choose a dataset sample", names)
        chosen = samples[0]
        for s in samples:
            if s["filename"] == chosen_name:
                chosen = s
                break

        if st.button("Load Dataset Sample", type="primary"):
            rec = load_file_into_session(chosen["path"], chosen["filename"], source="dataset_sample")
            st.success(f"Loaded `{rec['filename']}` ({rec['width']}x{rec['height']}).")

st.markdown("---")
st.subheader("Active Workspace Image")
active = get_active_record()
if active:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.image(bgr_to_rgb(active["bgr"]), caption=f"Active: {active['filename']}", width="stretch")
    with c2:
        meta_rows = [
            {"Property": "Filename", "Value": active["filename"]},
            {"Property": "Format & Mode", "Value": f"{active['format']} ({active['mode']})"},
            {"Property": "Original Size", "Value": f"{active['width']} x {active['height']} px"},
            {"Property": "Working Size", "Value": f"{active['working_width']} x {active['working_height']} px"},
            {"Property": "Channels", "Value": str(active["channels"])},
            {"Property": "File Size", "Value": f"{active['file_size_kb']} KB ({active['file_size_mb']} MB)"},
            {"Property": "Aspect Ratio", "Value": str(active["aspect_ratio"])},
            {"Property": "Source", "Value": active["source"]},
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)

reg = st.session_state["images_registry"]
if reg:
    st.markdown("**Loaded Images in Session**")
    reg_rows = []
    for iid, r in reg.items():
        reg_rows.append({
            "ID": iid,
            "Filename": r["filename"],
            "Format": r["format"],
            "Dimensions": f"{r['width']}x{r['height']}",
            "Channels": r["channels"],
            "Size (KB)": r["file_size_kb"],
            "Source": r["source"],
        })
    st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)
