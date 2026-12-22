# Edge Detection Studio

import streamlit as st
from modules.edge_detection import canny_edges, laplacian_edges, prewitt_edges, roberts_edges, sobel_edges
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("edge_detection")
bgr = rec["bgr"]

render_page_header(
    "Edge Detection",
    "Extract boundaries with Sobel, Prewitt, Roberts Cross, Laplacian (LoG), and Canny operators.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox("Operator", ["Canny", "Sobel", "Prewitt", "Roberts Cross", "Laplacian"])
    params = {}

    if op == "Sobel":
        params["ksize"] = st.selectbox("Kernel Size", [3, 5, 7], index=0)
        out_bgr, info = sobel_edges(bgr, params["ksize"])
        short_lbl = f"Sobel({params['ksize']})"
    elif op == "Prewitt":
        out_bgr, info = prewitt_edges(bgr)
        short_lbl = "Prewitt"
    elif op == "Roberts Cross":
        out_bgr, info = roberts_edges(bgr)
        short_lbl = "Roberts"
    elif op == "Laplacian":
        params["ksize"] = st.selectbox("Kernel Size", [3, 5], index=0)
        params["blur_first"] = st.checkbox("Gaussian Pre-Blur (LoG)", value=True)
        out_bgr, info = laplacian_edges(bgr, params["ksize"], params["blur_first"])
        short_lbl = "LoG" if params["blur_first"] else "Laplacian"
    else:
        params["low_thresh"] = st.slider("Lower Threshold", 10, 180, 60, 5)
        params["high_thresh"] = st.slider("Upper Threshold", 40, 250, 160, 5)
        params["sigma"] = st.slider("Gaussian Sigma", 0.5, 3.0, 1.0, 0.2)
        out_bgr, info = canny_edges(bgr, params["low_thresh"], params["high_thresh"], params["sigma"])
        short_lbl = f"Canny({params['low_thresh']}/{params['high_thresh']})"
        st.metric("Edge Density", f"{info['edge_density_pct']}%")

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Edge Detection",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        download_name=f"edges_{rec['filename']}",
    )
