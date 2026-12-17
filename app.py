"""
AI-Based Intelligent Image Processing and Analysis System
Course: DSC4019 – Digital Image Processing (M.Tech Data Science)
Main Entry Point: streamlit run app.py
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.dataset_analysis import load_verified_audit
from utils.image_utils import MODELS_DIR, init_session_state, list_sample_images
from utils.visualizations import render_page_header

st.set_page_config(
    page_title="DSC4019 · AI Image Processing System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

render_page_header(
    "AI-Based Intelligent Image Processing and Analysis System",
    "DSC4019 – Digital Image Processing · M.Tech Data Science Integrated Platform",
)

audit = load_verified_audit()
samples = list_sample_images()
reg = st.session_state["images_registry"]
history = st.session_state["processing_history"]

# KPI Metrics Row (all values computed from actual dataset audit & live session state)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Images (Audited)", f"{audit.get('total_files', len(samples))}")
c2.metric("Cloud Sample Gallery", f"{len(samples)} PNGs")
c3.metric("Session Loaded Images", f"{len(reg)}")
c4.metric("Executed DIP Runs", f"{len(history)}")

st.markdown(
    """
    <div class="info-card">
        <h4>System Overview</h4>
        <p>
            This integrated platform implements spatial enhancement, sharpening, linear/non-linear filtering,
            2D Fourier frequency analysis, JPEG DCT &amp; Haar Wavelet compression, thresholding segmentation,
            edge detection, mathematical morphology, color/shape/GLCM texture feature extraction,
            leakage-free classical machine learning, quantitative evaluation, and PDF/CSV reporting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dataset Summary Visualizations (calculated from real dataset audit & extracted features)
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Dataset Resolution & Format Profile")
    top_dims = audit.get("top_10_dimensions", [])
    if top_dims:
        dim_df = pd.DataFrame(top_dims, columns=["Resolution", "Count"])
        fig_dims = px.bar(
            dim_df,
            x="Resolution",
            y="Count",
            title="Top 10 Image Resolutions Across Dataset (800 PNGs)",
            color_discrete_sequence=["#38BDF8"],
        )
        fig_dims.update_layout(
            template="plotly_dark",
            paper_bgcolor="#131B2B",
            plot_bgcolor="#0B0F17",
            height=330,
            margin=dict(l=25, r=20, t=42, b=35),
        )
        st.plotly_chart(fig_dims, width='stretch')
    else:
        st.info("Supported input formats: JPG, JPEG, PNG, BMP, TIFF.")

with col_right:
    st.subheader("Dataset Visual Feature Distribution")
    feat_csv = os.path.join(MODELS_DIR, "dataset_features.csv")
    if os.path.exists(feat_csv):
        fdf = pd.read_csv(feat_csv)
        fig_feat = px.scatter(
            fdf,
            x="hsv_sat_mean",
            y="glcm_contrast",
            color="canny_edge_density_pct",
            hover_data=["filename", "colorfulness_index"],
            title=f"Saturation vs GLCM Texture Contrast ({len(fdf)} Sampled Dataset Images)",
            labels={
                "hsv_sat_mean": "Mean HSV Saturation",
                "glcm_contrast": "GLCM Texture Contrast",
                "canny_edge_density_pct": "Edge Density (%)",
            },
            color_continuous_scale="Viridis",
        )
        fig_feat.update_layout(
            template="plotly_dark",
            paper_bgcolor="#131B2B",
            plot_bgcolor="#0B0F17",
            height=330,
            margin=dict(l=25, r=20, t=42, b=35),
        )
        st.plotly_chart(fig_feat, width='stretch')

# Supported Formats & Dataset Summary Table
col_a, col_b = st.columns([1, 1.3])
with col_a:
    st.subheader("Supported Formats & Dataset Summary")
    summary_rows = [
        {"Property": "Dataset Directory", "Value": "Dataset/ (800 PNG:RGB photographs, untouched)"},
        {"Property": "Supported Upload Formats", "Value": "JPG, JPEG, PNG, BMP, TIFF"},
        {"Property": "Verified Dimensions Range", "Value": f"{audit.get('width', {}).get('min', '?')}-{audit.get('width', {}).get('max', '?')} px (W) x {audit.get('height', {}).get('min', '?')}-{audit.get('height', {}).get('max', '?')} px (H)"},
        {"Property": "Dataset Size & Integrity", "Value": f"{audit.get('file_size_mb', {}).get('total_gb', 3.291)} GB · {audit.get('corrupted_count', 0)} corrupt · {audit.get('exact_file_duplicates_count', 0)} duplicates"},
        {"Property": "Ground-Truth Class Labels", "Value": "None present (unlabeled photographs)"},
    ]
    st.dataframe(pd.DataFrame(summary_rows), width='stretch', hide_index=True)

with col_b:
    st.subheader("Available Processing Modules")
    modules_catalog = pd.DataFrame([
        {"Page": "1. Dataset Explorer", "Capabilities": "Format distribution, dimensions, corrupt & SHA-256 duplicate checks"},
        {"Page": "2. Image Acquisition", "Capabilities": "Single/multi-file upload, header verification, dataset sample loader"},
        {"Page": "3-6. Spatial & Spectral", "Capabilities": "Enhancement, Histograms, Sharpening, Spatial Filters, DFT/FFT"},
        {"Page": "7. Compression", "Capabilities": "JPEG DCT quality scaling & PyWavelets Haar DWT (LL/LH/HL/HH)"},
        {"Page": "8-10. Vision Ops", "Capabilities": "Thresholding, Sobel/Prewitt/Roberts/Laplacian/Canny, Morphology"},
        {"Page": "11-14. Analysis", "Capabilities": "Color/Shape/GLCM Features, Classical ML, Metrics, PDF/CSV Reports"},
    ])
    st.dataframe(modules_catalog, width='stretch', hide_index=True)

st.subheader("Recent Processing Activity & Session History")
if history:
    hist_df = pd.DataFrame([
        {
            "Time": h["timestamp"],
            "Image": h["filename"],
            "Module": h["module"],
            "Algorithm": h["algorithm"],
            "MSE": h["metrics"].get("mse"),
            "PSNR (dB)": h["metrics"].get("psnr_db"),
            "SSIM": h["metrics"].get("ssim"),
            "Latency (ms)": h["metrics"].get("processing_time_ms"),
        }
        for h in history
    ])
    st.dataframe(hist_df, width='stretch', hide_index=True)
else:
    st.info("No operations executed in this session yet. Navigate to any processing module in the left sidebar to begin.")
