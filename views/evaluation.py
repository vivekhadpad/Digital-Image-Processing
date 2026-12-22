# Evaluation History & Metric Comparison

import pandas as pd
import plotly.express as px
import streamlit as st
from modules.reporting import evaluation_history_to_csv_bytes
from utils.image_utils import get_active_record, init_session_state
from utils.visualizations import render_metrics_panel, render_page_header

init_session_state()
render_page_header(
    "Evaluation History",
    "Compare MSE, PSNR, SSIM, sharpness, edge strength, compression ratio, and runtime across runs.",
    rec=get_active_record(),
)

history = st.session_state.get("processing_history", [])
latest = st.session_state.get("latest_result")

if not history:
    st.info("No logged runs yet. Run any tool and click Commit to Pipeline or Log to Evaluation.")
else:
    if latest:
        st.subheader(f"Latest: {latest['algorithm']} ({latest['filename']})")
        render_metrics_panel(latest["metrics"])

    st.subheader("Run Comparison Table")
    rows = []
    for item in history:
        m = item["metrics"]
        psnr_val = m.get("psnr_db") if isinstance(m.get("psnr_db"), (int, float)) else None
        rows.append({
            "Time": item["timestamp"],
            "Image": item["filename"],
            "Tool": item["module"],
            "Operation": item["algorithm"],
            "MSE": m.get("mse"),
            "PSNR (dB)": psnr_val,
            "SSIM": m.get("ssim"),
            "Orig Sharpness": m.get("original_sharpness"),
            "Proc Sharpness": m.get("processed_sharpness"),
            "Comp Ratio": m.get("compression_ratio"),
            "Time (ms)": m.get("processing_time_ms"),
        })

    eval_df = pd.DataFrame(rows)
    st.dataframe(eval_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_lat = px.bar(eval_df, x="Operation", y="Time (ms)", color="Tool", title="Execution Latency (ms)")
        fig_lat.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#0D1117", height=330)
        st.plotly_chart(fig_lat, width="stretch")

    with c2:
        fig_sharp = px.bar(eval_df, x="Operation", y="Proc Sharpness", color="Tool", title="Output Sharpness (Laplacian Var)")
        fig_sharp.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#0D1117", height=330)
        st.plotly_chart(fig_sharp, width="stretch")

    st.download_button(
        label="Export Evaluation CSV",
        data=evaluation_history_to_csv_bytes(history),
        file_name="evaluation_metrics.csv",
        mime="text/csv",
        type="primary",
    )
