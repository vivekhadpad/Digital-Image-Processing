"""Page 4: Image Sharpening."""

from __future__ import annotations

import streamlit as st

from modules.sharpening import (
    high_boost_filtering,
    laplacian_sharpening,
    sobel_sharpening,
    unsharp_masking,
)
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Image Sharpening · VisionLab AI", layout="wide")
render_page_header(
    "4. Image Sharpening",
    "Laplacian sharpening, Unsharp masking, High-boost filtering, and Sobel gradient-based sharpening.",
)

rec = require_active_record("Image Sharpening")
bgr = rec["bgr"]

op = st.selectbox(
    "Select Sharpening Algorithm",
    [
        "Laplacian Sharpening",
        "Unsharp Masking",
        "High-Boost Filtering",
        "Sobel-Based Sharpening",
    ],
)

params = {}
if op == "Laplacian Sharpening":
    c1, c2 = st.columns(2)
    params["strength"] = c1.slider("Laplacian Weight (c)", 0.1, 2.0, 0.6, 0.1)
    params["ksize"] = c2.selectbox("Kernel Size", [3, 5], index=0)
    out_bgr, info = laplacian_sharpening(bgr, params["strength"], params["ksize"])
elif op == "Unsharp Masking":
    c1, c2 = st.columns(2)
    params["sigma"] = c1.slider("Gaussian Blur Sigma", 0.5, 4.0, 1.5, 0.1)
    params["amount"] = c2.slider("Detail Amount", 0.2, 2.5, 1.2, 0.1)
    out_bgr, info = unsharp_masking(bgr, params["sigma"], params["amount"])
elif op == "High-Boost Filtering":
    c1, c2 = st.columns(2)
    params["boost_k"] = c1.slider("High-Boost Factor (k >= 1)", 1.0, 3.5, 1.8, 0.1)
    params["sigma"] = c2.slider("Low-Pass Sigma", 0.5, 4.0, 1.5, 0.1)
    out_bgr, info = high_boost_filtering(bgr, params["boost_k"], params["sigma"])
else:
    params["weight"] = st.slider("Sobel Gradient Weight", 0.1, 1.2, 0.45, 0.05)
    out_bgr, info = sobel_sharpening(bgr, params["weight"])

metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"]
)

st.info(f"**{info['algorithm']}:** {info['purpose']}")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"sharpened_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports", type="secondary"):
    record_processing_run(rec, "Image Sharpening", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved sharpening run to evaluation history.")
