"""Page 3: Image Enhancement & Histogram Processing."""

from __future__ import annotations

import streamlit as st

from modules.enhancement import (
    adjust_brightness,
    adjust_contrast,
    clahe_enhancement,
    convert_to_grayscale,
    gamma_correction,
    global_histogram_equalization,
)
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import (
    plot_rgb_and_gray_histogram,
    render_before_after,
    render_metrics_panel,
    render_page_header,
)

st.set_page_config(page_title="Enhancement & Histograms · VisionLab AI", layout="wide")
render_page_header(
    "3. Image Enhancement & Histogram Processing",
    "Grayscale conversion, brightness, contrast, global histogram equalization, CLAHE, gamma correction, and RGB/Gray histograms.",
)

rec = require_active_record("Image Enhancement")
bgr = rec["bgr"]

op = st.selectbox(
    "Select Enhancement Operation",
    [
        "Grayscale Conversion",
        "Brightness Adjustment",
        "Contrast Adjustment",
        "Histogram Equalization (Global YCrCb)",
        "CLAHE (Adaptive Local)",
        "Gamma Correction",
    ],
)

params = {}
if op == "Brightness Adjustment":
    params["beta"] = st.slider("Brightness Offset (beta)", -120, 120, 30, 5)
    out_bgr, info = adjust_brightness(bgr, params["beta"])
elif op == "Contrast Adjustment":
    params["alpha"] = st.slider("Contrast Gain (alpha)", 0.25, 2.5, 1.35, 0.05)
    out_bgr, info = adjust_contrast(bgr, params["alpha"])
elif op == "Histogram Equalization (Global YCrCb)":
    out_bgr, info = global_histogram_equalization(bgr)
elif op == "CLAHE (Adaptive Local)":
    c1, c2 = st.columns(2)
    params["clip_limit"] = c1.slider("CLAHE Clip Limit", 0.5, 8.0, 2.0, 0.5)
    params["tile_size"] = c2.slider("Tile Grid Size", 4, 16, 8, 2)
    out_bgr, info = clahe_enhancement(bgr, params["clip_limit"], params["tile_size"])
elif op == "Gamma Correction":
    params["gamma"] = st.slider("Gamma Value (gamma)", 0.25, 3.0, 1.4, 0.05)
    out_bgr, info = gamma_correction(bgr, params["gamma"])
else:
    out_bgr, info = convert_to_grayscale(bgr)

metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"]
)

st.info(f"**{info['algorithm']}:** {info['purpose']}")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"enhanced_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports", type="secondary"):
    record_processing_run(rec, "Enhancement", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved run to session evaluation history and PDF report queue.")

h1, h2 = st.columns(2)
with h1:
    st.plotly_chart(plot_rgb_and_gray_histogram(bgr, "Original RGB & Grayscale Histogram"), width='stretch')
with h2:
    st.plotly_chart(plot_rgb_and_gray_histogram(out_bgr, "Processed RGB & Grayscale Histogram"), width='stretch')
