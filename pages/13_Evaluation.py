"""Page 13: Image Quality & Performance Evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.reporting import evaluation_history_to_csv_bytes
from utils.image_utils import init_session_state
from utils.visualizations import render_metrics_panel, render_page_header

st.set_page_config(page_title="Evaluation · VisionLab AI", layout="wide")
init_session_state()

render_page_header(
    "13. Image Quality & Performance Evaluation",
    "MSE, PSNR, SSIM, Variance of Laplacian Sharpness, Sobel Edge Strength, Dimensions, File Size, Compression Ratio, and Latency.",
)

history = st.session_state.get("processing_history", [])
latest = st.session_state.get("latest_result")

if not history:
    st.info("No saved runs yet. Execute an algorithm in Modules 3–10 and click **Save Run to Evaluation History** to compare results here.")
else:
    if latest:
        st.subheader(f"Latest Run: {latest['algorithm']} ({latest['filename']})")
        render_metrics_panel(latest["metrics"])

    st.subheader("All Saved Evaluation Runs")
    rows = []
    for h in history:
        m = h["metrics"]
        rows.append({
            "Timestamp": h["timestamp"],
            "Image": h["filename"],
            "Module": h["module"],
            "Algorithm": h["algorithm"],
            "MSE": m.get("mse"),
            "PSNR (dB)": m.get("psnr_db") if isinstance(m.get("psnr_db"), (int, float)) else None,
            "SSIM": m.get("ssim"),
            "Orig Sharpness": m.get("original_sharpness"),
            "Proc Sharpness": m.get("processed_sharpness"),
            "Proc Edge Strength": m.get("processed_edge_strength"),
            "Orig Dims": m.get("original_dimensions"),
            "Proc Dims": m.get("processed_dimensions"),
            "Orig Size (KB)": m.get("original_size_kb"),
            "Proc Size (KB)": m.get("processed_size_kb"),
            "Comp Ratio": m.get("compression_ratio"),
            "Time (ms)": m.get("processing_time_ms"),
        })
    eval_df = pd.DataFrame(rows)
    st.dataframe(eval_df, width='stretch', hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_lat = px.bar(
            eval_df,
            x="Algorithm",
            y="Time (ms)",
            color="Module",
            title="Processing Latency Comparison (ms)",
        )
        fig_lat.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", plot_bgcolor="#0B0F17", height=340)
        st.plotly_chart(fig_lat, width='stretch')

    with c2:
        fig_sharp = px.bar(
            eval_df,
            x="Algorithm",
            y="Proc Sharpness",
            color="Module",
            title="Processed Sharpness (Variance of Laplacian)",
        )
        fig_sharp.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", plot_bgcolor="#0B0F17", height=340)
        st.plotly_chart(fig_sharp, width='stretch')

    st.download_button(
        label="Export Evaluation Results to CSV",
        data=evaluation_history_to_csv_bytes(history),
        file_name="evaluation_metrics.csv",
        mime="text/csv",
        type="primary",
    )
