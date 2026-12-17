"""Page 14: Report Generation (Session PDF, System Benchmark PDF, and CSV Exports)."""

from __future__ import annotations

import os
import time

import streamlit as st

from modules.reporting import (
    build_session_pdf_report,
    evaluation_history_to_csv_bytes,
    features_to_csv_bytes,
)
from utils.image_utils import REPORTS_DIR, encode_png_bytes, require_active_record
from utils.visualizations import render_page_header

st.set_page_config(page_title="Reports & Export · VisionLab AI", layout="wide")
render_page_header(
    "14. Report Generation & Exports",
    "Generate downloadable PDF analysis reports from live session runs, export feature and evaluation CSVs, and download processed images.",
)

rec = require_active_record("Reports")
latest_run = st.session_state.get("latest_result")
features_map = st.session_state.get("extracted_features", {})
active_features = features_map.get(rec["image_id"])
ml_res = st.session_state.get("ml_results")
ml_pred = st.session_state.get("ml_predictions", {}).get(rec["image_id"])
history = st.session_state.get("processing_history", [])

c1, c2 = st.columns(2)

with c1:
    st.subheader("1. Session Analysis PDF Report")
    conclusion_input = st.text_area(
        "Summary Note for Report",
        value=(
            "All spatial, spectral, feature, and evaluation metrics in this report were computed directly "
            "from the selected image using the VisionLab AI processing pipeline."
        ),
    )
    if st.button("Generate Session PDF Report", type="primary"):
        pdf_name = f"VisionLab_Session_Report_{rec['image_id']}_{int(time.time())}.pdf"
        pdf_path = os.path.join(REPORTS_DIR, pdf_name)
        build_session_pdf_report(
            output_pdf_path=pdf_path,
            image_record=rec,
            latest_run=latest_run,
            features_bundle=active_features,
            ml_results=ml_res,
            ml_prediction=ml_pred,
            conclusion_text=conclusion_input,
        )
        with open(pdf_path, "rb") as fp:
            st.session_state["last_session_pdf"] = (pdf_name, fp.read())
        st.success(f"Generated `{pdf_name}`.")

    if "last_session_pdf" in st.session_state:
        fname, pdf_bytes = st.session_state["last_session_pdf"]
        st.download_button(
            label=f"Download {fname}",
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf",
        )

with c2:
    st.subheader("2. System Benchmark Report & CSV Exports")
    bench_pdf = os.path.join(REPORTS_DIR, "System_Benchmark_Report.pdf")
    if os.path.exists(bench_pdf):
        with open(bench_pdf, "rb") as fp:
            st.download_button(
                label="Download System Technical & Benchmark Report (PDF)",
                data=fp.read(),
                file_name="System_Benchmark_Report.pdf",
                mime="application/pdf",
                type="primary",
            )
    else:
        st.info("System benchmark report PDF will appear here once generated at `reports/System_Benchmark_Report.pdf`.")

    if features_map:
        all_rows = [{"image_id": iid, "filename": val["filename"], **val["flat"]} for iid, val in features_map.items()]
        st.download_button(
            label="Export Extracted Features (CSV)",
            data=features_to_csv_bytes(all_rows),
            file_name="extracted_features.csv",
            mime="text/csv",
        )

    if history:
        st.download_button(
            label="Export Evaluation Metrics History (CSV)",
            data=evaluation_history_to_csv_bytes(history),
            file_name="evaluation_metrics.csv",
            mime="text/csv",
        )

    if latest_run is not None:
        st.download_button(
            label="Download Latest Processed Image (PNG)",
            data=encode_png_bytes(latest_run["processed_bgr"]),
            file_name=f"processed_{rec['filename']}",
            mime="image/png",
        )
