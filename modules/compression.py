# Image compression: JPEG DCT and Haar Wavelet Transform (PyWavelets)

import time
import cv2
import numpy as np
import pywt


def jpeg_compression(bgr, quality=40):
    start = time.perf_counter()
    q = max(5, min(95, int(quality)))
    raw_bytes_count = int(bgr.size)

    _, png_buf = cv2.imencode(".png", bgr)
    png_size_kb = round(len(png_buf) / 1024.0, 2)

    ok, jpg_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")

    jpg_bytes = int(len(jpg_buf))
    decoded = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    compressed_kb = round(jpg_bytes / 1024.0, 2)
    raw_kb = round(raw_bytes_count / 1024.0, 2)
    ratio_vs_raw = round(raw_bytes_count / float(max(1, jpg_bytes)), 2)
    ratio_vs_png = round(len(png_buf) / float(max(1, jpg_bytes)), 2)

    return decoded, {
        "algorithm": f"JPEG DCT Compression (Quality = {q})",
        "purpose": "Splits the image into 8x8 blocks, runs DCT, quantizes high frequencies based on quality Q, and compresses the data.",
        "processing_time_ms": round(elapsed_ms, 3),
        "raw_size_kb": raw_kb,
        "png_size_kb": png_size_kb,
        "compressed_size_kb": compressed_kb,
        "compression_ratio": ratio_vs_raw,
        "compression_ratio_vs_png": ratio_vs_png,
        "space_saving_pct": round((1.0 - jpg_bytes / float(max(1, raw_bytes_count))) * 100.0, 2),
        "applicability": "compression",
    }


def _normalize_band(band, use_abs=True):
    arr = np.abs(band) if use_abs else band
    return cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def haar_wavelet_transform(bgr, threshold=15.0):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape

    # Run 1-level 2D Haar wavelet decomposition
    ll, (lh, hl, hh) = pywt.dwt2(gray, "haar")

    # Build a 2x2 grid image showing all 4 sub-bands
    ll_u8 = _normalize_band(ll, use_abs=False)
    lh_u8 = _normalize_band(lh, use_abs=True)
    hl_u8 = _normalize_band(hl, use_abs=True)
    hh_u8 = _normalize_band(hh, use_abs=True)

    top_row = np.hstack([ll_u8, lh_u8])
    bottom_row = np.hstack([hl_u8, hh_u8])
    mosaic = np.vstack([top_row, bottom_row])
    mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)

    mh, mw = mosaic_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = [
        ("LL (Approx)", (10, 24)),
        ("LH (Horiz)", (mw // 2 + 10, 24)),
        ("HL (Vert)", (10, mh // 2 + 24)),
        ("HH (Diag)", (mw // 2 + 10, mh // 2 + 24)),
    ]
    for text, pos in labels:
        cv2.putText(mosaic_bgr, text, pos, font, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(mosaic_bgr, text, pos, font, 0.65, (56, 189, 248), 1, cv2.LINE_AA)

    # Zero out small detail coefficients before inverse reconstruction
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
    recon = recon[:h, :w]
    recon_u8 = np.clip(np.round(recon), 0, 255).astype(np.uint8)
    recon_bgr = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return recon_bgr, mosaic_bgr, {
        "algorithm": f"Haar 2D Wavelet Transform & Thresholding (T={t_val:.1f})",
        "purpose": "Splits brightness into LL approximation and LH/HL/HH detail bands, zeros small details, and reconstructs via Inverse DWT.",
        "processing_time_ms": round(elapsed_ms, 3),
        "total_coefficients": int(total_coeffs),
        "nonzero_coefficients": nonzero_coeffs,
        "zeroed_sparsity_pct": sparsity_pct,
        "compression_ratio": sparse_ratio,
        "applicability": "compression",
    }
