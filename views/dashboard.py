# Workspace Overview Dashboard

import os
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.dataset_analysis import load_verified_audit
from utils.image_utils import MODELS_DIR, get_active_record, init_session_state, list_sample_images
from utils.visualizations import bgr_to_rgb, render_page_header

init_session_state()
active = get_active_record()

render_page_header(
    "Workspace Overview",
    "AI-Based Intelligent Image Processing and Analysis System",
    rec=active,
)

audit = load_verified_audit()
samples = list_sample_images()
reg = st.session_state["images_registry"]
history = st.session_state["processing_history"]
pipe_count = len(active.get("pipeline_steps", [])) if active else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Photos", str(audit.get("total_files", len(samples))))
c2.metric("Loaded in Session", str(len(reg)))
c3.metric("Active Pipeline Steps", str(pipe_count))
c4.metric("Logged Evaluations", str(len(history)))

# Active image preview + dataset charts
top_left, top_right = st.columns([1.0, 2.2])

with top_left:
    st.subheader("Active Image")
    if active:
        st.image(bgr_to_rgb(active["bgr"]), caption=f"{active['filename']} ({active['working_width']}x{active['working_height']})", width="stretch")
        steps = active.get("pipeline_steps", [])
        if steps:
            st.caption("Applied steps: " + " -> ".join(steps))
        else:
            st.caption("Original baseline image (no steps applied yet).")
    else:
        st.info("Upload an image in Image Acquisition to begin.")

with top_right:
    tab_res, tab_feat = st.tabs(["Resolution Profile", "Dataset Feature Map"])
    with tab_res:
        top_dims = audit.get("top_10_dimensions", [])
        if top_dims:
            dim_df = pd.DataFrame(top_dims, columns=["Resolution", "Count"])
            fig_dims = px.bar(dim_df, x="Resolution", y="Count", color_discrete_sequence=["#58A6FF"])
            fig_dims.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161B22",
                plot_bgcolor="#0D1117",
                height=300,
                margin=dict(l=20, r=20, t=20, b=35),
            )
            st.plotly_chart(fig_dims, width="stretch")

    with tab_feat:
        feat_csv = os.path.join(MODELS_DIR, "dataset_features.csv")
        if os.path.exists(feat_csv):
            fdf = pd.read_csv(feat_csv)
            fig_feat = px.scatter(
                fdf,
                x="hsv_sat_mean",
                y="glcm_contrast",
                color="canny_edge_density_pct",
                hover_data=["filename", "colorfulness_index"],
                labels={
                    "hsv_sat_mean": "Mean HSV Saturation",
                    "glcm_contrast": "GLCM Contrast",
                    "canny_edge_density_pct": "Edge Density (%)",
                },
                color_continuous_scale="Viridis",
            )
            fig_feat.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161B22",
                plot_bgcolor="#0D1117",
                height=300,
                margin=dict(l=20, r=20, t=20, b=35),
            )
            st.plotly_chart(fig_feat, width="stretch")

st.subheader("Recent Processing Log")
if history:
    hist_rows = []
    for item in history:
        m = item["metrics"]
        hist_rows.append({
            "Time": item["timestamp"],
            "Image": item["filename"],
            "Tool": item["module"],
            "Operation": item["algorithm"],
            "MSE": m.get("mse"),
            "PSNR (dB)": m.get("psnr_db"),
            "SSIM": m.get("ssim"),
            "Time (ms)": m.get("processing_time_ms"),
        })
    st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
else:
    st.caption("No logged runs yet. Use any tool in the left sidebar and click Commit to Pipeline or Log to Evaluation.")
