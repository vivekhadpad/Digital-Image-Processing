# Enhancement & Histogram Studio

import streamlit as st
from modules.enhancement import (
    adjust_brightness,
    adjust_contrast,
    clahe_enhancement,
    convert_to_grayscale,
    gamma_correction,
    global_histogram_equalization,
)
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("enhancement")
bgr = rec["bgr"]

render_page_header(
    "Enhancement & Histograms",
    "Adjust exposure, tonal range, local contrast, and inspect live RGB and luminance histograms.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox(
        "Operation",
        [
            "CLAHE (Adaptive Local)",
            "Histogram Equalization (Global)",
            "Brightness Adjustment",
            "Contrast Adjustment",
            "Gamma Correction",
            "Grayscale Conversion",
        ],
    )

    params = {}
    if op == "Brightness Adjustment":
        params["beta"] = st.slider("Brightness (beta)", -120, 120, 30, 5)
        out_bgr, info = adjust_brightness(bgr, params["beta"])
        short_lbl = f"Bright({params['beta']:+d})"
    elif op == "Contrast Adjustment":
        params["alpha"] = st.slider("Contrast Gain (alpha)", 0.25, 2.5, 1.35, 0.05)
        out_bgr, info = adjust_contrast(bgr, params["alpha"])
        short_lbl = f"Contrast({params['alpha']:.2f})"
    elif op == "Histogram Equalization (Global)":
        out_bgr, info = global_histogram_equalization(bgr)
        short_lbl = "HistEq"
    elif op == "CLAHE (Adaptive Local)":
        params["clip_limit"] = st.slider("Clip Limit", 0.5, 8.0, 2.0, 0.5)
        params["tile_size"] = st.slider("Tile Grid", 4, 16, 8, 2)
        out_bgr, info = clahe_enhancement(bgr, params["clip_limit"], params["tile_size"])
        short_lbl = f"CLAHE({params['clip_limit']:.1f})"
    elif op == "Gamma Correction":
        params["gamma"] = st.slider("Gamma", 0.25, 3.0, 1.4, 0.05)
        out_bgr, info = gamma_correction(bgr, params["gamma"])
        short_lbl = f"Gamma({params['gamma']:.2f})"
    else:
        out_bgr, info = convert_to_grayscale(bgr)
        short_lbl = "Grayscale"

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Enhancement",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        show_histograms=True,
        download_name=f"enhanced_{rec['filename']}",
    )
