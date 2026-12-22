# Image Compression & Wavelet Studio

import cv2
import streamlit as st
from modules.compression import haar_wavelet_transform, jpeg_compression
from utils.image_utils import require_active_record
from utils.metrics import compute_evaluation_metrics
from utils.visualizations import render_page_header, render_studio_canvas

rec = require_active_record("compression")
bgr = rec["bgr"]

render_page_header(
    "Compression & Wavelets",
    "Evaluate JPEG DCT rate-distortion tradeoffs and 2D Haar Discrete Wavelet sub-band thresholding.",
    rec=rec,
)

ctrl_col, view_col = st.columns([1.0, 2.35], gap="large")

with ctrl_col:
    mode = st.radio("Compression Method", ["JPEG (DCT)", "Haar Wavelet (PyWavelets)"])

    if mode == "JPEG (DCT)":
        quality = st.slider("JPEG Quality (5-95)", 5, 95, 35, 5)
        out_bgr, info = jpeg_compression(bgr, quality=quality)
        metrics = compute_evaluation_metrics(
            bgr,
            out_bgr,
            info["processing_time_ms"],
            applicability="compression",
            original_size_kb=info["raw_size_kb"],
            compressed_size_kb=info["compressed_size_kb"],
            compression_ratio=info["compression_ratio"],
        )
        params = {"quality": quality}
        short_lbl = f"JPEG(Q={quality})"
        extra_bgr = None
        extra_cap = ""

        st.metric("Compressed Size", f"{info['compressed_size_kb']} KB", delta=f"-{info['space_saving_pct']}% vs raw")
        st.metric("Compression Ratio", f"{info['compression_ratio']} : 1")

        _, jpg_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        st.download_button("Download .JPG", data=jpg_buf.tobytes(), file_name=f"compressed_q{quality}.jpg", mime="image/jpeg", width="stretch")
    else:
        thresh = st.slider("Detail Sub-Band Threshold", 0.0, 80.0, 15.0, 2.5)
        out_bgr, mosaic_bgr, info = haar_wavelet_transform(bgr, threshold=thresh)
        metrics = compute_evaluation_metrics(
            bgr,
            out_bgr,
            info["processing_time_ms"],
            applicability="reconstruction",
            compression_ratio=info["compression_ratio"],
        )
        params = {"threshold": thresh}
        short_lbl = f"Haar(T={int(thresh)})"
        extra_bgr = mosaic_bgr
        extra_cap = "Wavelet Sub-Bands (LL/LH/HL/HH)"

        st.metric("Zeroed Details", f"{info['zeroed_sparsity_pct']}%")
        st.metric("Kept Coefficients", f"{info['nonzero_coefficients']:,} / {info['total_coefficients']:,}")

    with st.popover("Method Details", width="stretch"):
        st.write(f"**{info['algorithm']}**")
        st.write(info["purpose"])

with view_col:
    render_studio_canvas(
        rec=rec,
        processed_bgr=out_bgr,
        module_name="Compression",
        algorithm_label=short_lbl,
        params=params,
        metrics=metrics,
        explanation=info["purpose"],
        extra_bgr=extra_bgr,
        extra_caption=extra_cap,
        download_name=f"compressed_{rec['filename']}",
    )
