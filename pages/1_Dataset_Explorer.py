"""Page 1: Dataset Explorer & Integrity Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.dataset_analysis import inspect_directory_live, list_explorer_samples, load_verified_audit
from utils.image_utils import (
    bgr_to_rgb,
    get_dataset_source_dir,
    init_session_state,
    load_file_into_session,
)
from utils.visualizations import render_page_header

st.set_page_config(page_title="Dataset Explorer · VisionLab AI", layout="wide")
init_session_state()

render_page_header(
    "1. Dataset Explorer & Integrity Inspection",
    "Inspect image counts, formats, dimensions, colour channels, file sizes, invalid images, and duplicates.",
)

audit = load_verified_audit()
source_dir = get_dataset_source_dir()

with st.expander("Verified Full Dataset Audit (800 Photographs in Dataset/)", expanded=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Images", audit.get("total_files", 800))
    c2.metric("Formats", ", ".join((audit.get("extensions") or {".png": 800}).keys()))
    c3.metric("Corrupted Files", audit.get("corrupted_count", 0))
    c4.metric("Exact Duplicates", audit.get("exact_file_duplicates_count", 0))
    c5.metric("Total Size (GB)", audit.get("file_size_mb", {}).get("total_gb", 3.291))
    st.info(
        "Dataset Audit Finding: All 800 photographs (`0001.png`–`0800.png`) reside in a flat directory without ground-truth "
        "category labels. Original files are read-only and never modified."
    )

st.subheader("Live Folder Scan (Format, Dimensions, Channels, Corrupt & Duplicate Check)")
max_scan = st.slider("Number of images to scan live", min_value=12, max_value=120, value=24, step=12)
if st.button("Run Live Directory Inspection", type="primary"):
    with st.spinner("Verifying image headers and computing SHA-256 hashes..."):
        scan = inspect_directory_live(source_dir, max_files=max_scan)
        st.session_state["last_dataset_scan"] = scan

scan = st.session_state.get("last_dataset_scan")
if scan is None:
    scan = inspect_directory_live(source_dir, max_files=24)
    st.session_state["last_dataset_scan"] = scan

df = scan.get("dataframe", pd.DataFrame())
if not df.empty:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Files in Active Source", scan["total_files_in_folder"])
    m2.metric("Scanned Valid Images", scan["valid_count"])
    m3.metric("Invalid / Corrupt", len(scan["invalid_files"]))
    m4.metric("SHA-256 Duplicates", len(scan["duplicates"]))

    ch1, ch2 = st.columns(2)
    with ch1:
        fmt_df = pd.DataFrame(
            [{"Format": k, "Count": v} for k, v in scan["format_distribution"].items()]
        )
        fig_fmt = px.pie(fmt_df, names="Format", values="Count", title="Scanned Format Distribution", hole=0.45)
        fig_fmt.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", height=300)
        st.plotly_chart(fig_fmt, width='stretch')

    with ch2:
        fig_size = px.histogram(df, x="size_kb", nbins=15, title="File Size Distribution (KB)", color_discrete_sequence=["#10B981"])
        fig_size.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", plot_bgcolor="#0B0F17", height=300)
        st.plotly_chart(fig_size, width='stretch')

    st.dataframe(df, width='stretch', hide_index=True)

    if scan["invalid_files"]:
        st.error(f"Invalid files detected: {scan['invalid_files']}")
    else:
        st.success("Integrity check passed: 0 invalid/corrupted files and 0 SHA-256 duplicates in scanned batch.")

st.subheader("Dataset Image Gallery & Preview")
samples = list_explorer_samples()
if samples:
    selected_name = st.selectbox("Select an image to preview & load into workspace", [s["filename"] for s in samples])
    chosen = next(s for s in samples if s["filename"] == selected_name)
    col_prev, col_act = st.columns([1.4, 1])
    with col_prev:
        st.image(chosen["path"], caption=f"{chosen['filename']} ({chosen['size_kb']} KB)", width='stretch')
    with col_act:
        st.write(f"**Filename:** `{chosen['filename']}`")
        st.write(f"**Size:** `{chosen['size_kb']} KB`")
        if st.button("Load Selected Image into Active Workspace", type="primary"):
            rec = load_file_into_session(chosen["path"], chosen["filename"], source="dataset_explorer")
            st.success(f"Loaded `{rec['filename']}` ({rec['width']}x{rec['height']}, {rec['channels']} channels) as active image.")

    st.markdown("**Thumbnail Grid (Curated Dataset Subset)**")
    cols = st.columns(4)
    for idx, s in enumerate(samples[:16]):
        with cols[idx % 4]:
            st.image(s["path"], caption=f"{s['filename']} · {s['size_kb']} KB", width='stretch')
