# Main Streamlit dashboard (run with: streamlit run app.py)

import os
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.dataset_analysis import load_verified_audit
from utils.image_utils import MODELS_DIR, init_session_state, list_sample_images
from utils.visualizations import render_page_header

st.set_page_config(
    page_title="AI-Based Intelligent Image Processing and Analysis System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

render_page_header(
    "AI-Based Intelligent Image Processing & Analysis System",
    "Spatial & Frequency Filtering, Compression, Feature Extraction, and Classical Machine Learning",
)

audit = load_verified_audit()
samples = list_sample_images()
reg = st.session_state["images_registry"]
history = st.session_state["processing_history"]

# Top metric cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Images (Audited)", str(audit.get("total_files", len(samples))))
c2.metric("Sample Gallery", f"{len(samples)} PNGs")
c3.metric("Session Loaded Images", str(len(reg)))
c4.metric("Executed Runs", str(len(history)))

st.markdown(
    """
    <div class="info-card">
        <h4>Overview</h4>
        <p>
            This workspace brings together image enhancement, sharpening, spatial filtering,
            2D Fourier frequency analysis, JPEG and Haar Wavelet compression, thresholding segmentation,
            edge detection, morphology, feature extraction, classical machine learning, and PDF/CSV reports.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dataset summary charts
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Dataset Resolutions")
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
        st.plotly_chart(fig_dims, width="stretch")

with col_right:
    st.subheader("Visual Feature Distribution")
    feat_csv = os.path.join(MODELS_DIR, "dataset_features.csv")
    if os.path.exists(feat_csv):
        fdf = pd.read_csv(feat_csv)
        fig_feat = px.scatter(
            fdf,
            x="hsv_sat_mean",
            y="glcm_contrast",
            color="canny_edge_density_pct",
            hover_data=["filename", "colorfulness_index"],
            title=f"Saturation vs GLCM Texture Contrast ({len(fdf)} Sampled Images)",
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
        st.plotly_chart(fig_feat, width="stretch")

col_a, col_b = st.columns([1, 1.3])
with col_a:
    st.subheader("Dataset Summary")
    w_info = audit.get("width", {})
    h_info = audit.get("height", {})
    size_gb = audit.get("file_size_mb", {}).get("total_gb", 3.291)
    summary_rows = [
        {"Property": "Dataset Folder", "Value": "Dataset/ (800 PNG RGB photos)"},
        {"Property": "Supported Formats", "Value": "JPG, JPEG, PNG, BMP, TIFF"},
        {"Property": "Dimensions Range", "Value": f"{w_info.get('min', '?')}-{w_info.get('max', '?')} x {h_info.get('min', '?')}-{h_info.get('max', '?')} px"},
        {"Property": "Size & Integrity", "Value": f"{size_gb} GB · {audit.get('corrupted_count', 0)} corrupt · {audit.get('exact_file_duplicates_count', 0)} duplicates"},
        {"Property": "Class Labels", "Value": "None in folder (unlabeled photos)"},
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

with col_b:
    st.subheader("Modules")
    modules_catalog = [
        {"Page": "1. Dataset Explorer", "What It Does": "Check formats, sizes, corrupted files, and duplicates"},
        {"Page": "2. Image Acquisition", "What It Does": "Upload JPG/PNG/BMP/TIFF images or pick dataset samples"},
        {"Page": "3-6. Spatial & Frequency", "What It Does": "Enhancement, Sharpening, Smoothing Filters, DFT/FFT"},
        {"Page": "7. Compression", "What It Does": "JPEG DCT quality slider and Haar Wavelet sub-bands"},
        {"Page": "8-10. Vision Tools", "What It Does": "Thresholding, Edge Detectors, Morphology"},
        {"Page": "11-14. Analysis", "What It Does": "Feature Extraction, ML Comparison, Metrics, PDF/CSV Reports"},
    ]
    st.dataframe(pd.DataFrame(modules_catalog), width="stretch", hide_index=True)

st.subheader("Recent Processing History")
if history:
    hist_rows = []
    for item in history:
        m = item["metrics"]
        hist_rows.append({
            "Time": item["timestamp"],
            "Image": item["filename"],
            "Module": item["module"],
            "Algorithm": item["algorithm"],
            "MSE": m.get("mse"),
            "PSNR (dB)": m.get("psnr_db"),
            "SSIM": m.get("ssim"),
            "Latency (ms)": m.get("processing_time_ms"),
        })
    st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
else:
    st.info("No operations saved yet. Pick a module in the left sidebar to start.")
