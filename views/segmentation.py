# Threshold Segmentation Studio

import streamlit as st
from modules.segmentation import (
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    binary_threshold,
    global_threshold,
    inverse_binary_threshold,
    otsu_threshold,
)
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("segmentation")
bgr = rec["bgr"]

render_page_header(
    "Threshold Segmentation",
    "Separate foreground objects from background using global, Otsu, and adaptive thresholding.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox(
        "Method",
        [
            "Otsu Automatic",
            "Global Thresholding",
            "Binary Thresholding",
            "Inverse Binary",
            "Adaptive Mean",
            "Adaptive Gaussian",
        ],
    )
    params = {}
    if op in ("Global Thresholding", "Binary Thresholding"):
        params["threshold"] = st.slider("Threshold (T)", 0, 255, 127, 1)
        out_bgr, info = global_threshold(bgr, params["threshold"]) if op == "Global Thresholding" else binary_threshold(bgr, params["threshold"])
        short_lbl = f"Thresh({params['threshold']})"
    elif op == "Inverse Binary":
        params["threshold"] = st.slider("Threshold (T)", 0, 255, 127, 1)
        out_bgr, info = inverse_binary_threshold(bgr, params["threshold"])
        short_lbl = f"InvThresh({params['threshold']})"
    elif op == "Otsu Automatic":
        out_bgr, info = otsu_threshold(bgr)
        short_lbl = f"Otsu(T={info['optimal_threshold']})"
    elif op == "Adaptive Mean":
        params["block_size"] = st.slider("Block Size", 3, 45, 15, 2)
        params["c_val"] = st.slider("Constant (C)", -20, 20, 4, 1)
        out_bgr, info = adaptive_mean_threshold(bgr, params["block_size"], params["c_val"])
        short_lbl = f"AdaptMean({params['block_size']})"
    else:
        params["block_size"] = st.slider("Block Size", 3, 45, 15, 2)
        params["c_val"] = st.slider("Constant (C)", -20, 20, 4, 1)
        out_bgr, info = adaptive_gaussian_threshold(bgr, params["block_size"], params["c_val"])
        short_lbl = f"AdaptGauss({params['block_size']})"

    st.metric("Foreground Area", f"{info['foreground_pct']}%")
    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Segmentation",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        download_name=f"mask_{rec['filename']}",
    )
