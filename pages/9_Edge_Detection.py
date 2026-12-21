# Page 9: Edge Detection

import streamlit as st
from modules.edge_detection import canny_edges, laplacian_edges, prewitt_edges, roberts_edges, sobel_edges
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Edge Detection", layout="wide")
render_page_header(
    "9. Edge Detection Operators",
    "Sobel, Prewitt, Roberts, Laplacian, and Canny edge detection.",
)

rec = require_active_record("Edge Detection")
bgr = rec["bgr"]

op = st.selectbox(
    "Choose an edge detector",
    ["Sobel Operator", "Prewitt Operator", "Roberts Operator", "Laplacian Operator", "Canny Edge Detection"],
)

params = {}
if op == "Sobel Operator":
    params["ksize"] = st.selectbox("Kernel Size", [3, 5, 7], index=0)
    out_bgr, info = sobel_edges(bgr, params["ksize"])
elif op == "Prewitt Operator":
    out_bgr, info = prewitt_edges(bgr)
elif op == "Roberts Operator":
    out_bgr, info = roberts_edges(bgr)
elif op == "Laplacian Operator":
    c1, c2 = st.columns(2)
    params["ksize"] = c1.selectbox("Kernel Size", [3, 5], index=0)
    params["blur_first"] = c2.checkbox("Apply 3x3 Gaussian Blur First (LoG)", value=True)
    out_bgr, info = laplacian_edges(bgr, params["ksize"], params["blur_first"])
else:
    c1, c2, c3 = st.columns(3)
    params["low_thresh"] = c1.slider("Lower Threshold", 10, 180, 60, 5)
    params["high_thresh"] = c2.slider("Upper Threshold", 40, 250, 160, 5)
    params["sigma"] = c3.slider("Gaussian Sigma", 0.5, 3.0, 1.0, 0.2)
    out_bgr, info = canny_edges(bgr, params["low_thresh"], params["high_thresh"], params["sigma"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

st.info(f"**{info['algorithm']}:** {info['purpose']}")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"edges_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to History & Reports"):
    record_processing_run(rec, "Edge Detection", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved edge detection run to session history.")
