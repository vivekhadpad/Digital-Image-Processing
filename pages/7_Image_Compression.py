"""Page 7: Image Compression (JPEG DCT & Haar Wavelet Transform via PyWavelets)."""

from __future__ import annotations

import cv2
import streamlit as st

from modules.compression import haar_wavelet_transform, jpeg_compression
from utils.image_utils import bgr_to_rgb, encode_png_bytes, record_processing_run, require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_before_after, render_metrics_panel, render_page_header

st.set_page_config(page_title="Image Compression · VisionLab AI", layout="wide")
render_page_header(
    "7. Image Compression & Wavelet Transform",
    "JPEG DCT lossy compression with file-size rate-distortion metrics, plus 2D Haar Discrete Wavelet Transform (LL, LH, HL, HH).",
)

rec = require_active_record("Image Compression")
bgr = rec["bgr"]

tab_jpeg, tab_haar = st.tabs(["JPEG Compression (DCT)", "Haar Wavelet Transform (PyWavelets)"])

with tab_jpeg:
    quality = st.slider("JPEG Quality Factor (5 = max compression, 95 = high fidelity)", 5, 95, 35, 5)
    jpg_bgr, j_info = jpeg_compression(bgr, quality=quality)
    j_metrics = compute_evaluation_metrics(
        bgr,
        jpg_bgr,
        j_info["processing_time_ms"],
        applicability="compression",
        original_size_kb=j_info["raw_size_kb"],
        compressed_size_kb=j_info["compressed_size_kb"],
        compression_ratio=j_info["compression_ratio"],
    )

    st.info(f"**{j_info['algorithm']}:** {j_info['purpose']}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw Buffer Size", f"{j_info['raw_size_kb']} KB")
    k2.metric("Compressed JPEG Size", f"{j_info['compressed_size_kb']} KB")
    k3.metric("Compression Ratio (vs Raw)", f"{j_info['compression_ratio']} : 1")
    k4.metric("Ratio vs Lossless PNG", f"{j_info['compression_ratio_vs_png']} : 1")

    render_before_after(bgr, jpg_bgr, "Original Image", f"JPEG Compressed (Q={quality})", f"compressed_q{quality}.png")
    render_metrics_panel(j_metrics)

    _, jpg_raw_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    st.download_button(
        label=f"Download Actual .JPG File ({j_info['compressed_size_kb']} KB)",
        data=jpg_raw_buf.tobytes(),
        file_name=f"compressed_q{quality}.jpg",
        mime="image/jpeg",
    )

    if st.button("Save JPEG Run to Evaluation History", key="save_jpg"):
        record_processing_run(rec, "Compression", j_info["algorithm"], {"quality": quality}, jpg_bgr, j_metrics, j_info["purpose"])
        st.success("Saved JPEG compression run to evaluation history.")

with tab_haar:
    thresh = st.slider("Detail Sub-Band Threshold (LH, HL, HH hard thresholding)", 0.0, 80.0, 15.0, 2.5)
    w_recon_bgr, w_mosaic_bgr, w_info = haar_wavelet_transform(bgr, threshold=thresh)
    w_metrics = compute_evaluation_metrics(
        bgr,
        w_recon_bgr,
        w_info["processing_time_ms"],
        applicability="reconstruction",
        compression_ratio=w_info["compression_ratio"],
    )

    st.info(f"**{w_info['algorithm']}:** {w_info['purpose']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Wavelet Coeffs", f"{w_info['total_coefficients']:,}")
    m2.metric("Retained Non-Zero Coeffs", f"{w_info['nonzero_coefficients']:,}")
    m3.metric("Sparsity (Zeroed Detail %)", f"{w_info['zeroed_sparsity_pct']}%")

    c1, c2, c3 = st.columns(3)
    c1.image(bgr_to_rgb(bgr), caption="Original Image", width='stretch')
    c2.image(bgr_to_rgb(w_mosaic_bgr), caption="Haar DWT Sub-Bands (LL | LH / HL | HH)", width='stretch')
    c3.image(bgr_to_rgb(w_recon_bgr), caption=f"Inverse Haar DWT Reconstruction (T={thresh})", width='stretch')

    st.download_button(
        "Download Wavelet Reconstructed Image (PNG)",
        data=encode_png_bytes(w_recon_bgr),
        file_name=f"haar_recon_t{int(thresh)}.png",
        mime="image/png",
        type="primary",
    )
    render_metrics_panel(w_metrics)

    if st.button("Save Haar Wavelet Run to Evaluation History", key="save_haar"):
        record_processing_run(rec, "Wavelet Compression", w_info["algorithm"], {"threshold": thresh}, w_recon_bgr, w_metrics, w_info["purpose"])
        st.success("Saved Haar Wavelet run to evaluation history.")
