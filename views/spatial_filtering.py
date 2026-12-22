# Spatial Filtering Studio

import streamlit as st
from modules.spatial_filtering import bilateral_filter, gaussian_filter, mean_filter, median_filter
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("spatial_filtering")
bgr = rec["bgr"]

render_page_header(
    "Spatial Filtering",
    "Compare linear smoothing against non-linear median and edge-preserving bilateral filters.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox("Filter", ["Bilateral Filtering", "Gaussian Filtering", "Median Filtering", "Mean (Box) Filtering"])
    params = {}

    if op == "Mean (Box) Filtering":
        params["ksize"] = st.slider("Kernel Size", 3, 21, 5, 2)
        out_bgr, info = mean_filter(bgr, params["ksize"])
        short_lbl = f"Mean({params['ksize']})"
    elif op == "Gaussian Filtering":
        params["ksize"] = st.slider("Kernel Size", 3, 21, 5, 2)
        params["sigma"] = st.slider("Sigma", 0.3, 6.0, 1.4, 0.1)
        out_bgr, info = gaussian_filter(bgr, params["ksize"], params["sigma"])
        short_lbl = f"Gaussian({params['ksize']})"
    elif op == "Median Filtering":
        params["ksize"] = st.slider("Kernel Size", 3, 15, 5, 2)
        out_bgr, info = median_filter(bgr, params["ksize"])
        short_lbl = f"Median({params['ksize']})"
    else:
        params["diameter"] = st.slider("Diameter (d)", 3, 17, 9, 2)
        params["sigma_color"] = st.slider("Sigma Color", 10.0, 150.0, 75.0, 5.0)
        params["sigma_space"] = st.slider("Sigma Space", 10.0, 150.0, 75.0, 5.0)
        out_bgr, info = bilateral_filter(bgr, params["diameter"], params["sigma_color"], params["sigma_space"])
        short_lbl = f"Bilateral(d={params['diameter']})"

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Spatial Filtering",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        download_name=f"filtered_{rec['filename']}",
    )
