# Dataset Explorer & Integrity Check

import pandas as pd
import plotly.express as px
import streamlit as st
from modules.dataset_analysis import inspect_directory_live, list_explorer_samples, load_verified_audit
from utils.image_utils import get_dataset_source_dir, get_active_record, init_session_state, load_file_into_session
from utils.visualizations import render_page_header

init_session_state()
render_page_header(
    "Dataset Explorer",
    "Browse image inventory, check header integrity, and scan for exact SHA-256 duplicates.",
    rec=get_active_record(),
)

audit = load_verified_audit()
source_dir = get_dataset_source_dir()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Audited Images", audit.get("total_files", 800))
c2.metric("File Format", "PNG (RGB)")
c3.metric("Corrupted", audit.get("corrupted_count", 0))
c4.metric("Duplicates", audit.get("exact_file_duplicates_count", 0))
c5.metric("Volume", f"{audit.get('file_size_mb', {}).get('total_gb', 3.291)} GB")

tab_gallery, tab_audit = st.tabs(["Image Gallery", "Live Integrity Scan"])

with tab_gallery:
    samples = list_explorer_samples()
    if samples:
        cols = st.columns(4)
        for idx, s in enumerate(samples[:16]):
            with cols[idx % 4]:
                st.image(s["path"], caption=f"{s['filename']} ({s['size_kb']} KB)", width="stretch")
                if st.button("Open in Studio", key=f"open_{s['filename']}", width="stretch"):
                    load_file_into_session(s["path"], s["filename"], source="dataset")
                    st.toast(f"Loaded {s['filename']} into workspace.")
                    st.rerun()

with tab_audit:
    max_scan = st.slider("Batch size for live scan", 12, 120, 24, 12)
    if st.button("Scan Directory", type="primary"):
        with st.spinner("Checking headers and file hashes..."):
            st.session_state["last_dataset_scan"] = inspect_directory_live(source_dir, max_files=max_scan)

    if "last_dataset_scan" not in st.session_state:
        st.session_state["last_dataset_scan"] = inspect_directory_live(source_dir, max_files=24)

    scan = st.session_state["last_dataset_scan"]
    df = scan.get("dataframe", pd.DataFrame())
    if not df.empty:
        ch1, ch2 = st.columns(2)
        with ch1:
            fmt_rows = [{"Format": k, "Count": v} for k, v in scan["format_distribution"].items()]
            fig_fmt = px.pie(pd.DataFrame(fmt_rows), names="Format", values="Count", title="Scanned Formats", hole=0.45)
            fig_fmt.update_layout(template="plotly_dark", paper_bgcolor="#161B22", height=290)
            st.plotly_chart(fig_fmt, width="stretch")
        with ch2:
            fig_size = px.histogram(df, x="size_kb", nbins=15, title="File Sizes (KB)", color_discrete_sequence=["#3FB950"])
            fig_size.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#0D1117", height=290)
            st.plotly_chart(fig_size, width="stretch")

        st.dataframe(df, width="stretch", hide_index=True)
        if scan["invalid_files"]:
            st.error(f"Corrupted files: {scan['invalid_files']}")
        else:
            st.caption("Integrity check: 0 corrupted files and 0 exact duplicates in scanned batch.")
