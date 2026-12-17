"""Page 8: Image Segmentation (Thresholding Techniques)."""

from __future__ import annotations

import streamlit as st

from modules.segmentation import (
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    binary_threshold,
    global_threshold,
    inverse_binary_threshold,
    otsu_threshold,
)
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Segmentation · VisionLab AI", layout="wide")
render_page_header(
    "8. Image Segmentation & Thresholding",
    "Global, Binary, Inverse Binary, Otsu automatic, Adaptive Mean, and Adaptive Gaussian thresholding.",
)

rec = require_active_record("Image Segmentation")
bgr = rec["bgr"]

op = st.selectbox(
    "Select Thresholding Method",
    [
        "Global Thresholding",
        "Binary Thresholding",
        "Inverse Binary Thresholding",
        "Otsu Thresholding",
        "Adaptive Mean Thresholding",
        "Adaptive Gaussian Thresholding",
    ],
)

params = {}
if op in ("Global Thresholding", "Binary Thresholding"):
    params["threshold"] = st.slider("Threshold Value (T)", 0, 255, 127, 1)
    out_bgr, info = global_threshold(bgr, params["threshold"]) if op == "Global Thresholding" else binary_threshold(bgr, params["threshold"])
elif op == "Inverse Binary Thresholding":
    params["threshold"] = st.slider("Threshold Value (T)", 0, 255, 127, 1)
    out_bgr, info = inverse_binary_threshold(bgr, params["threshold"])
elif op == "Otsu Thresholding":
    out_bgr, info = otsu_threshold(bgr)
elif op == "Adaptive Mean Thresholding":
    c1, c2 = st.columns(2)
    params["block_size"] = c1.slider("Neighborhood Block Size (odd)", 3, 45, 15, 2)
    params["c_val"] = c2.slider("Offset Constant (C)", -20, 20, 4, 1)
    out_bgr, info = adaptive_mean_threshold(bgr, params["block_size"], params["c_val"])
else:
    c1, c2 = st.columns(2)
    params["block_size"] = c1.slider("Neighborhood Block Size (odd)", 3, 45, 15, 2)
    params["c_val"] = c2.slider("Offset Constant (C)", -20, 20, 4, 1)
    out_bgr, info = adaptive_gaussian_threshold(bgr, params["block_size"], params["c_val"])

metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"]
)

st.info(f"**{info['algorithm']}:** {info['purpose']} (Foreground pixels: `{info['foreground_pct']}%`)")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"segmented_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports"):
    record_processing_run(rec, "Segmentation", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved segmentation run to evaluation history.")
