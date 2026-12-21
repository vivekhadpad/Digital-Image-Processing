# Page 10: Morphological Operations

import streamlit as st
from modules.morphology import apply_morphology
from utils.image_utils import record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Morphology", layout="wide")
render_page_header(
    "10. Morphological Operations",
    "Erosion, Dilation, Opening, and Closing using Rectangle, Ellipse, or Cross kernels.",
)

rec = require_active_record("Morphology")
bgr = rec["bgr"]

c1, c2, c3, c4 = st.columns(4)
op = c1.selectbox("Operation", ["Erosion", "Dilation", "Opening", "Closing"])
shape = c2.selectbox("Kernel Shape", ["Rectangle", "Ellipse", "Cross"])
ksize = c3.slider("Kernel Size (odd)", 3, 19, 5, 2)
iterations = c4.slider("Iterations", 1, 5, 1, 1)

domain = st.radio("Input Image Type", ["Binary (Otsu Mask)", "Grayscale"], horizontal=True)
domain_key = "binary" if domain.startswith("Binary") else "grayscale"

out_bgr, info = apply_morphology(
    bgr, operation=op.lower(), shape=shape.lower(), ksize=ksize, iterations=iterations, domain=domain_key
)
metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["applicability"])

st.info(f"**{info['algorithm']}:** {info['purpose']} (White area: `{info['foreground_pct']}%`)")
render_before_after(bgr, out_bgr, "Original Image", info["algorithm"], f"morph_{op.lower()}_{rec['filename']}")
render_metrics_panel(metrics)

if st.button("Save Run to History & Reports"):
    params = {"operation": op, "shape": shape, "ksize": ksize, "iterations": iterations, "domain": domain_key}
    record_processing_run(rec, "Morphology", info["algorithm"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved morphological run to session history.")
