# Image Sharpening Studio

import streamlit as st
from modules.sharpening import high_boost_filtering, laplacian_sharpening, sobel_sharpening, unsharp_masking
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("sharpening")
bgr = rec["bgr"]

render_page_header(
    "Image Sharpening",
    "Enhance fine edges and surface detail using first- and second-order derivative operators.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox("Method", ["Unsharp Masking", "Laplacian Sharpening", "High-Boost Filtering", "Sobel Gradient Sharpening"])
    params = {}

    if op == "Laplacian Sharpening":
        params["strength"] = st.slider("Weight", 0.1, 2.0, 0.6, 0.1)
        params["ksize"] = st.selectbox("Kernel", [3, 5], index=0)
        out_bgr, info = laplacian_sharpening(bgr, params["strength"], params["ksize"])
        short_lbl = f"LapSharp({params['strength']:.1f})"
    elif op == "Unsharp Masking":
        params["sigma"] = st.slider("Blur Sigma", 0.5, 4.0, 1.5, 0.1)
        params["amount"] = st.slider("Amount", 0.2, 2.5, 1.2, 0.1)
        out_bgr, info = unsharp_masking(bgr, params["sigma"], params["amount"])
        short_lbl = f"Unsharp({params['amount']:.1f})"
    elif op == "High-Boost Filtering":
        params["boost_k"] = st.slider("Boost (k >= 1)", 1.0, 3.5, 1.8, 0.1)
        params["sigma"] = st.slider("Blur Sigma", 0.5, 4.0, 1.5, 0.1)
        out_bgr, info = high_boost_filtering(bgr, params["boost_k"], params["sigma"])
        short_lbl = f"HighBoost({params['boost_k']:.1f})"
    else:
        params["weight"] = st.slider("Gradient Weight", 0.1, 1.2, 0.45, 0.05)
        out_bgr, info = sobel_sharpening(bgr, params["weight"])
        short_lbl = f"SobelSharp({params['weight']:.2f})"

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Sharpening",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        download_name=f"sharpened_{rec['filename']}",
    )
