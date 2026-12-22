# Frequency Domain Analysis Studio

import streamlit as st
from modules.frequency import compute_dft_and_fft, fft_reconstruction_demo, frequency_filter_and_reconstruct
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("frequency")
bgr = rec["bgr"]

render_page_header(
    "Frequency Analysis",
    "2D DFT, FFT magnitude spectra, Ideal/Butterworth/Gaussian frequency masks, and Inverse FFT reconstruction.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    op = st.selectbox(
        "Transform / Filter",
        [
            "Low-Pass Filter & Inverse FFT",
            "High-Pass Filter & Inverse FFT",
            "FFT Magnitude Spectrum",
            "OpenCV 2D DFT Spectrum",
            "Full Inverse FFT Reconstruction",
        ],
    )
    params = {}
    spec_bgr = None

    if op == "FFT Magnitude Spectrum":
        out_bgr, info = compute_dft_and_fft(bgr, method="fft")
        short_lbl = "FFT Spectrum"
    elif op == "OpenCV 2D DFT Spectrum":
        out_bgr, info = compute_dft_and_fft(bgr, method="dft")
        short_lbl = "DFT Spectrum"
    elif "Filter" in op:
        mode = "lowpass" if "Low-Pass" in op else "highpass"
        params["filter_type"] = st.selectbox("Transfer Function", ["gaussian", "butterworth", "ideal"])
        params["cutoff_ratio"] = st.slider("Cutoff Ratio", 0.04, 0.70, 0.18, 0.02)
        params["order"] = st.slider("Butterworth Order", 1, 5, 2, 1)
        out_bgr, spec_bgr, info = frequency_filter_and_reconstruct(
            bgr, mode=mode, filter_type=params["filter_type"], cutoff_ratio=params["cutoff_ratio"], order=params["order"]
        )
        short_lbl = f"{params['filter_type'].title()} {mode[:3].upper()}"
    else:
        out_bgr, spec_bgr, info = fft_reconstruction_demo(bgr)
        short_lbl = "IFFT Recon"

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['title']}**")
        st.write(info["purpose"])
        if "dc_component_magnitude" in info:
            st.caption(f"DC: {info['dc_component_magnitude']:,.1f} | Low-freq energy: {info['low_freq_energy_pct']:.1f}%")

metrics = compute_evaluation_metrics(bgr, out_bgr, info["processing_time_ms"], applicability=info["metric_applicability"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Frequency Domain",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        extra_bgr=spec_bgr,
        extra_caption="Filtered Spectrum",
        download_name=f"freq_{rec['filename']}",
    )
