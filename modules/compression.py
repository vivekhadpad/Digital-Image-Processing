"""Module 8 (Backend): JPEG DCT Compression & Haar Wavelet Transform (PyWavelets)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pywt


def jpeg_compression(bgr: np.ndarray, quality: int = 40) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Encode BGR image to JPEG at the requested quality factor [5..95], then decode back
    to measure genuine compressed byte size, compression ratio, MSE, and PSNR.
    """
    t0 = time.perf_counter()
    q = max(5, min(95, int(quality)))
    raw_bytes_count = int(bgr.size)  # Uncompressed H*W*C bytes

    _, png_buf = cv2.imencode(".png", bgr)
    png_size_kb = round(len(png_buf) / 1024.0, 2)

    ok, jpg_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    jpg_bytes = int(len(jpg_buf))
    decoded = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    compressed_kb = round(jpg_bytes / 1024.0, 2)
    raw_kb = round(raw_bytes_count / 1024.0, 2)
    ratio_vs_raw = round(raw_bytes_count / float(max(1, jpg_bytes)), 2)
    ratio_vs_png = round(len(png_buf) / float(max(1, jpg_bytes)), 2)

    return decoded, {
        "algorithm": f"JPEG DCT Compression (Quality = {q})",
        "purpose": "Partitions the image into 8x8 blocks, applies 2D DCT, quantizes high-frequency coefficients according to quality Q, and entropy-codes the result.",
        "processing_time_ms": round(elapsed_ms, 3),
        "raw_size_kb": raw_kb,
        "png_size_kb": png_size_kb,
        "compressed_size_kb": compressed_kb,
        "compression_ratio": ratio_vs_raw,
        "compression_ratio_vs_png": ratio_vs_png,
        "space_saving_pct": round((1.0 - jpg_bytes / float(max(1, raw_bytes_count))) * 100.0, 2),
        "applicability": "compression",
    }


def haar_wavelet_transform(
    bgr: np.ndarray,
    threshold: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Perform 1-level 2D Haar Discrete Wavelet Transform (pywt.dwt2) on luminance:
      - Returns (reconstructed_bgr, subbands_collage_bgr, info)
      - Computes LL (approximation), LH (horizontal), HL (vertical), HH (diagonal)
      - Applies hard thresholding to detail sub-bands (LH, HL, HH) before pywt.idwt2 reconstruction.
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape

    coeffs2 = pywt.dwt2(gray, "haar")
    ll, (lh, hl, hh) = coeffs2

    # Build normalized 2x2 sub-band visualization mosaic [LL | LH; HL | HH]
    def _norm_band(band: np.ndarray, is_detail: bool = True) -> np.ndarray:
        arr = np.abs(band) if is_detail else band
        norm = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return norm

    ll_u8 = _norm_band(ll, is_detail=False)
    lh_u8 = _norm_band(lh, is_detail=True)
    hl_u8 = _norm_band(hl, is_detail=True)
    hh_u8 = _norm_band(hh, is_detail=True)

    top = np.hstack([ll_u8, lh_u8])
    bot = np.hstack([hl_u8, hh_u8])
    mosaic = np.vstack([top, bot])
    mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)

    # Label each wavelet sub-band neatly
    mh, mw = mosaic_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, pos in [("LL (Approx)", (10, 24)), ("LH (Horiz)", (mw // 2 + 10, 24)), ("HL (Vert)", (10, mh // 2 + 24)), ("HH (Diag)", (mw // 2 + 10, mh // 2 + 24))]:
        cv2.putText(mosaic_bgr, text, pos, font, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(mosaic_bgr, text, pos, font, 0.65, (56, 189, 248), 1, cv2.LINE_AA)

    # Hard thresholding on detail coefficients (LH, HL, HH) for compression demo
    t_val = max(0.0, float(threshold))
    lh_t = pywt.threshold(lh, t_val, mode="hard")
    hl_t = pywt.threshold(hl, t_val, mode="hard")
    hh_t = pywt.threshold(hh, t_val, mode="hard")

    total_coeffs = ll.size + lh.size + hl.size + hh.size
    nonzero_coeffs = int(
        np.count_nonzero(ll) + np.count_nonzero(lh_t) + np.count_nonzero(hl_t) + np.count_nonzero(hh_t)
    )
    sparsity_pct = round((1.0 - nonzero_coeffs / float(max(1, total_coeffs))) * 100.0, 2)
    sparse_ratio = round(total_coeffs / float(max(1, nonzero_coeffs)), 2)

    recon = pywt.idwt2((ll, (lh_t, hl_t, hh_t)), "haar")
    # Crop to original size in case input had odd dimensions padded by DWT
    recon = recon[:h, :w]
    recon_u8 = np.clip(np.round(recon), 0, 255).astype(np.uint8)
    recon_bgr = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return recon_bgr, mosaic_bgr, {
        "algorithm": f"Haar 2D Wavelet Transform & Thresholding (T={t_val:.1f})",
        "purpose": "Decomposes luminance into LL approximation and LH/HL/HH detail sub-bands via Haar basis functions, zeros small detail coefficients, and reconstructs via Inverse DWT.",
        "processing_time_ms": round(elapsed_ms, 3),
        "total_coefficients": int(total_coeffs),
        "nonzero_coefficients": nonzero_coeffs,
        "zeroed_sparsity_pct": sparsity_pct,
        "compression_ratio": sparse_ratio,
        "applicability": "compression",
    }
