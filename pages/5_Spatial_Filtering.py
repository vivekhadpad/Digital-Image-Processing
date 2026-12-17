"""Page 5: Spatial Domain Filtering."""

from __future__ import annotations

import streamlit as st

from modules.spatial_filtering import (
    bilateral_filter,
    gaussian_filter,
    mean_filter,
    median_filter,
)
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Spatial Filtering · VisionLab AI", layout="wide")
render_page_header(
    "5. Spatial Domain Filtering",
    "Mean box filtering, Gaussian smoothing, non-linear Median filtering, and edge-preserving Bilateral filtering.",
)

rec = require_active_record("Spatial Filtering")
bgr = rec["bgr"]

op = st.selectbox(
    "Select Spatial Filter",
    ["Mean Filtering", "Gaussian Filtering", "Median Filtering", "Bilateral Filtering"],
)

params = {}
if op == "Mean Filtering":
    params["ksize"] = st.slider("Kernel Size (odd)", 3, 21, 5, 2)
    out_bgr, info = mean_filter(bgr, params["ksize"])
elif op == "Gaussian Filtering":
    c1, c2 = st.columns(2)
    params["ksize"] = c1.slider("Kernel Size (odd)", 3, 21, 5, 2)
    params["sigma"] = c2.slider("Gaussian Sigma", 0.3, 6.0, 1.4, 0.1)
    out_bgr, info = gaussian_filter(bgr, params["ksize"], params["sigma"])
elif op == "Median Filtering":
    params["ksize"] = st.slider("Median Kernel Size (odd)", 3, 15, 5, 2)
    out_bgr, info = median_filter(bgr, params["ksize"])
else:
    c1, c2, c3 = st.columns(3)
    params["diameter"] = c1.slider("Filter Diameter (d)", 3, 17, 9, 2)
    params["sigma_color"] = c2.slider("Sigma Color", 10.0, 150.0, 75.0, 5.0)
    params["sigma_space"] = c3.slider("Sigma Space", 10.0, 150.0, 75.0, 5.0)
    out_bgr, info = bilateral_filter(bgr, params["diameter"], params["sigma_color"], params["sigma_space"])

metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"]
)

st.info(f"**{info['algorithm']}:** {info['purpose']}")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"filtered_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports", type="secondary"):
    record_processing_run(rec, "Spatial Filtering", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved spatial filtering run to evaluation history.")
