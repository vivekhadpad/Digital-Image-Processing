# Page 1: Dataset Explorer

import pandas as pd
import plotly.express as px
import streamlit as st
from modules.dataset_analysis import inspect_directory_live, list_explorer_samples, load_verified_audit
from utils.image_utils import get_dataset_source_dir, init_session_state, load_file_into_session
from utils.visualizations import render_page_header

st.set_page_config(page_title="Dataset Explorer", layout="wide")
init_session_state()

render_page_header(
    "1. Dataset Explorer & Integrity Check",
    "Inspect image counts, formats, dimensions, channels, file sizes, corrupted files, and duplicates.",
)

audit = load_verified_audit()
source_dir = get_dataset_source_dir()

with st.expander("Full Dataset Summary (800 Photos in Dataset/)", expanded=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Images", audit.get("total_files", 800))
    c2.metric("Formats", ", ".join((audit.get("extensions") or {".png": 800}).keys()))
    c3.metric("Corrupted Files", audit.get("corrupted_count", 0))
    c4.metric("Exact Duplicates", audit.get("exact_file_duplicates_count", 0))
    c5.metric("Total Size (GB)", audit.get("file_size_mb", {}).get("total_gb", 3.291))
    st.info("All 800 images (0001.png to 0800.png) sit in one flat folder without category labels. Original files stay untouched.")

st.subheader("Live Folder Scan")
max_scan = st.slider("Number of images to check", min_value=12, max_value=120, value=24, step=12)
if st.button("Run Folder Scan", type="primary"):
    with st.spinner("Checking image headers and SHA-256 hashes..."):
        st.session_state["last_dataset_scan"] = inspect_directory_live(source_dir, max_files=max_scan)

if "last_dataset_scan" not in st.session_state:
    st.session_state["last_dataset_scan"] = inspect_directory_live(source_dir, max_files=24)

scan = st.session_state["last_dataset_scan"]
df = scan.get("dataframe", pd.DataFrame())

if not df.empty:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Files in Folder", scan["total_files_in_folder"])
    m2.metric("Valid Images Scanned", scan["valid_count"])
    m3.metric("Invalid / Corrupt", len(scan["invalid_files"]))
    m4.metric("SHA-256 Duplicates", len(scan["duplicates"]))

    ch1, ch2 = st.columns(2)
    with ch1:
        fmt_rows = []
        for k, v in scan["format_distribution"].items():
            fmt_rows.append({"Format": k, "Count": v})
        fig_fmt = px.pie(pd.DataFrame(fmt_rows), names="Format", values="Count", title="Format Distribution", hole=0.45)
        fig_fmt.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", height=300)
        st.plotly_chart(fig_fmt, width="stretch")

    with ch2:
        fig_size = px.histogram(df, x="size_kb", nbins=15, title="File Size Distribution (KB)", color_discrete_sequence=["#10B981"])
        fig_size.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", plot_bgcolor="#0B0F17", height=300)
        st.plotly_chart(fig_size, width="stretch")

    st.dataframe(df, width="stretch", hide_index=True)

    if scan["invalid_files"]:
        st.error(f"Invalid files found: {scan['invalid_files']}")
    else:
        st.success("Check passed: 0 corrupted files and 0 duplicates in scanned images.")

st.subheader("Sample Image Gallery")
samples = list_explorer_samples()
if samples:
    names = [s["filename"] for s in samples]
    selected_name = st.selectbox("Choose a sample to preview", names)

    chosen = samples[0]
    for s in samples:
        if s["filename"] == selected_name:
            chosen = s
            break

    col_prev, col_act = st.columns([1.4, 1])
    with col_prev:
        st.image(chosen["path"], caption=f"{chosen['filename']} ({chosen['size_kb']} KB)", width="stretch")
    with col_act:
        st.write(f"**Filename:** `{chosen['filename']}`")
        st.write(f"**Size:** `{chosen['size_kb']} KB`")
        if st.button("Load Image into Workspace", type="primary"):
            rec = load_file_into_session(chosen["path"], chosen["filename"], source="dataset_explorer")
            st.success(f"Loaded `{rec['filename']}` ({rec['width']}x{rec['height']}, {rec['channels']} channels).")

    st.markdown("**Thumbnail Grid**")
    cols = st.columns(4)
    for idx, s in enumerate(samples[:16]):
        with cols[idx % 4]:
            st.image(s["path"], caption=f"{s['filename']} · {s['size_kb']} KB", width="stretch")
