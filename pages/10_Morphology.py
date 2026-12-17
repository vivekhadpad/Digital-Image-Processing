"""Page 10: Morphological Operations."""

from __future__ import annotations

import streamlit as st

from modules.morphology import apply_morphology
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Morphology · VisionLab AI", layout="wide")
render_page_header(
    "10. Morphological Image Processing",
    "Erosion, Dilation, Opening, and Closing with Rectangular, Elliptical, and Cross-shaped structuring elements.",
)

rec = require_active_record("Morphology")
bgr = rec["bgr"]

c1, c2, c3, c4 = st.columns(4)
op = c1.selectbox("Operation", ["Erosion", "Dilation", "Opening", "Closing"])
shape = c2.selectbox("Structuring Element", ["Rectangle", "Ellipse", "Cross"])
ksize = c3.slider("Kernel Size (odd)", 3, 19, 5, 2)
iterations = c4.slider("Iterations", 1, 5, 1, 1)
domain = st.radio("Input Representation", ["Binary (Otsu Foreground Mask)", "Grayscale Intensity"], horizontal=True)
domain_key = "binary" if domain.startswith("Binary") else "grayscale"

out_bgr, info = apply_morphology(bgr, operation=op.lower(), shape=shape.lower(), ksize=ksize, iterations=iterations, domain=domain_key)
metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"]
)

st.info(f"**{info['algorithm']}:** {info['purpose']} (Foreground coverage: `{info['foreground_pct']}%`)")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"morph_{op.lower()}_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports"):
    record_processing_run(
        rec,
        "Morphology",
        info["algorithm"],
        {"operation": op, "shape": shape, "ksize": ksize, "iterations": iterations, "domain": domain_key},
        out_bgr,
        metrics,
        info["purpose"],
    )
    st.success("Saved morphological operation to evaluation history.")
