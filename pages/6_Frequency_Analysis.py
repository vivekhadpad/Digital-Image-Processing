"""Page 6: Frequency Domain Analysis (DFT, FFT, Filtering, Inverse FFT)."""

from __future__ import annotations

import streamlit as st

from modules.frequency import (
    compute_dft_and_fft,
    fft_reconstruction_demo,
    frequency_filter_and_reconstruct,
)
from utils.image_utils import bgr_to_rgb, encode_png_bytes, record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Frequency Analysis · VisionLab AI", layout="wide")
render_page_header(
    "6. Frequency Domain Analysis",
    "2D Discrete Fourier Transform (DFT), Fast Fourier Transform (FFT), magnitude spectrum, low/high-pass filtering, and Inverse FFT reconstruction.",
)

rec = require_active_record("Frequency Analysis")
bgr = rec["bgr"]

op = st.selectbox(
    "Select Frequency Operation",
    [
        "Fast Fourier Transform (FFT Magnitude Spectrum)",
        "Discrete Fourier Transform (OpenCV DFT)",
        "Low-Pass Filtering & Inverse FFT Reconstruction",
        "High-Pass Filtering & Inverse FFT Reconstruction",
        "Full-Spectrum Inverse FFT Reconstruction",
    ],
)

params = {}
spec_bgr = None
if op == "Fast Fourier Transform (FFT Magnitude Spectrum)":
    out_bgr, info = compute_dft_and_fft(bgr, method="fft")
elif op == "Discrete Fourier Transform (OpenCV DFT)":
    out_bgr, info = compute_dft_and_fft(bgr, method="dft")
elif op in ("Low-Pass Filtering & Inverse FFT Reconstruction", "High-Pass Filtering & Inverse FFT Reconstruction"):
    mode = "lowpass" if "Low-Pass" in op else "highpass"
    c1, c2, c3 = st.columns(3)
    params["filter_type"] = c1.selectbox("Filter Transfer Function", ["gaussian", "butterworth", "ideal"])
    params["cutoff_ratio"] = c2.slider("Cutoff Radius Ratio", 0.04, 0.70, 0.18, 0.02)
    params["order"] = c3.slider("Butterworth Order (n)", 1, 5, 2, 1)
    out_bgr, spec_bgr, info = frequency_filter_and_reconstruct(
        bgr,
        mode=mode,
        filter_type=params["filter_type"],
        cutoff_ratio=params["cutoff_ratio"],
        order=params["order"],
    )
else:
    out_bgr, spec_bgr, info = fft_reconstruction_demo(bgr)

metrics = compute_evaluation_metrics(
    bgr, out_bgr, info["processing_time_ms"], applicability=info["metric_applicability"]
)

st.info(f"**{info['title']}:** {info['purpose']}")

if spec_bgr is not None:
    c1, c2, c3 = st.columns(3)
    c1.image(bgr_to_rgb(bgr), caption="Original Image", width='stretch')
    c2.image(bgr_to_rgb(spec_bgr), caption="Centered Filtered Magnitude Spectrum", width='stretch')
    c3.image(bgr_to_rgb(out_bgr), caption="Inverse FFT Reconstructed Output", width='stretch')
    st.download_button(
        "Download Reconstructed Image (PNG)",
        data=encode_png_bytes(out_bgr),
        file_name=f"freq_recon_{rec['filename']}",
        mime="image/png",
        type="primary",
    )
else:
    render_before_after(bgr, out_bgr, "Original Image", info["title"], f"spectrum_{rec['filename']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("DC Component |F(0,0)|", f"{info.get('dc_component_magnitude', 0):,.1f}")
    m2.metric("Low-Freq Energy (%)", f"{info.get('low_freq_energy_pct', 0):.2f}%")
    m3.metric("High-Freq Energy (%)", f"{info.get('high_freq_energy_pct', 0):.2f}%")

render_metrics_panel(metrics)

if st.button("Save Run to Evaluation History & Reports", type="secondary"):
    record_processing_run(rec, "Frequency Domain", info["title"], params, out_bgr, metrics, info["purpose"])
    st.success("Saved frequency domain run to evaluation history.")
