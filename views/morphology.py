# Morphology Studio

import streamlit as st
from modules.morphology import apply_morphology
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("morphology")
bgr = rec["bgr"]

render_page_header(
    "Morphology",
    "Refine masks and intensity structures using Erosion, Dilation, Opening, and Closing.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox("Operation", ["Opening", "Closing", "Erosion", "Dilation"])
    shape = st.selectbox("Structuring Element", ["Rectangle", "Ellipse", "Cross"])
    ksize = st.slider("Kernel Size", 3, 19, 5, 2)
    iterations = st.slider("Iterations", 1, 5, 1, 1)
    domain = st.radio("Domain", ["Binary (Otsu Mask)", "Grayscale"], horizontal=True)
    domain_key = "binary" if domain.startswith("Binary") else "grayscale"

    out_bgr, info = apply_morphology(
        bgr, operation=op.lower(), shape=shape.lower(), ksize=ksize, iterations=iterations, domain=domain_key
    )
    params = {"operation": op, "shape": shape, "ksize": ksize, "iterations": iterations, "domain": domain_key}
    short_lbl = f"{op}({ksize}x{ksize})"

    st.metric("White Area", f"{info['foreground_pct']}%")
    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Morphology",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        download_name=f"morph_{op.lower()}_{rec['filename']}",
    )
