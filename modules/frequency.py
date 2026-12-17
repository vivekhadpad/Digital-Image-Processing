"""Module 3: Frequency Domain Analysis (DFT, FFT, Filtering, Reconstruction, Compression)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def _spectrum_to_bgr(fshift: np.ndarray) -> np.ndarray:
    """Convert a complex shifted 2D spectrum into a log-scaled visual BGR image."""
    magnitude = np.abs(fshift)
    log_mag = 20.0 * np.log1p(magnitude)
    norm = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def _frequency_mask(
    shape: Tuple[int, int],
    cutoff: float,
    mode: str = "lowpass",
    filter_type: str = "gaussian",
    order: int = 2,
) -> np.ndarray:
    """Construct a 2D centered frequency mask (Ideal, Gaussian, or Butterworth)."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y = np.arange(rows)[:, None] - crow
    x = np.arange(cols)[None, :] - ccol
    dist = np.sqrt(x * x + y * y)
    d0 = max(2.0, float(cutoff))

    ftype = filter_type.lower()
    if ftype == "ideal":
        mask = (dist <= d0).astype(np.float32)
    elif ftype == "butterworth":
        n = max(1, min(6, int(order)))
        with np.errstate(divide="ignore", invalid="ignore"):
            mask = 1.0 / (1.0 + np.power(dist / d0, 2 * n))
        mask = np.nan_to_num(mask, nan=1.0).astype(np.float32)
    else:  # gaussian
        mask = np.exp(-(dist ** 2) / (2.0 * (d0 ** 2))).astype(np.float32)

    if mode.lower() == "highpass":
        mask = 1.0 - mask
    return mask


def compute_dft_and_fft(bgr: np.ndarray, method: str = "fft") -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute 2D Discrete Fourier Transform (via OpenCV cv2.dft) or Fast Fourier Transform (via NumPy fft2),
    returning the log-magnitude spectrum visualization and exact spectral energy stats.
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    if method.lower() == "dft":
        dft = cv2.dft(gray, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft, axes=(0, 1))
        magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
        log_mag = 20.0 * np.log1p(magnitude)
        norm = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        spectrum_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        dc_val = float(magnitude[gray.shape[0] // 2, gray.shape[1] // 2])
        total_energy = float(np.sum(magnitude ** 2))
        title = "2D Discrete Fourier Transform (cv2.dft)"
        purpose = (
            "Decomposes spatial intensities into complex sinusoidal frequency components using OpenCV's "
            "mixed-radix DFT; center represents DC (mean brightness) and outer radii represent fine edges."
        )
    else:
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        spectrum_bgr = _spectrum_to_bgr(fshift)
        magnitude = np.abs(fshift)
        dc_val = float(magnitude[gray.shape[0] // 2, gray.shape[1] // 2])
        total_energy = float(np.sum(magnitude ** 2))
        title = "2D Fast Fourier Transform (FFT Magnitude Spectrum)"
        purpose = (
            "Computes the 2D frequency spectrum in O(MN log(MN)) time via Cooley-Tukey FFT; "
            "bright center encodes low-frequency smooth structure while outer regions encode sharp edges and noise."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r_low = max(4, int(min(h, w) * 0.1))
    y, x = np.ogrid[:h, :w]
    low_mask = ((x - cx) ** 2 + (y - cy) ** 2) <= (r_low ** 2)
    low_energy_pct = (float(np.sum((magnitude[low_mask]) ** 2)) / max(1e-9, total_energy)) * 100.0

    return spectrum_bgr, {
        "operation": method.lower(),
        "title": title,
        "purpose": purpose,
        "processing_time_ms": round(elapsed_ms, 3),
        "dc_component_magnitude": round(dc_val, 2),
        "low_freq_energy_pct": round(low_energy_pct, 2),
        "high_freq_energy_pct": round(100.0 - low_energy_pct, 2),
        "metric_applicability": "transform_non_spatial",
    }


def frequency_filter_and_reconstruct(
    bgr: np.ndarray,
    mode: str = "lowpass",
    filter_type: str = "gaussian",
    cutoff_ratio: float = 0.18,
    order: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Apply Ideal/Gaussian/Butterworth Low-Pass or High-Pass filter in the frequency domain
    and reconstruct the spatial image via inverse 2D FFT.

    Returns (reconstructed_bgr, filtered_spectrum_bgr, info).
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows, cols = gray.shape
    cutoff_ratio = max(0.02, min(0.85, float(cutoff_ratio)))
    cutoff_px = cutoff_ratio * (min(rows, cols) / 2.0)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mask = _frequency_mask((rows, cols), cutoff=cutoff_px, mode=mode, filter_type=filter_type, order=order)
    filtered_shift = fshift * mask

    spectrum_bgr = _spectrum_to_bgr(filtered_shift)
    f_ishift = np.fft.ifftshift(filtered_shift)
    reconstructed = np.real(np.fft.ifft2(f_ishift))

    if mode.lower() == "highpass":
        # Shift high-pass zero-mean response cleanly or show absolute edge energy scaled
        recon_vis = np.clip(np.abs(reconstructed), 0, 255).astype(np.uint8)
        title = f"{filter_type.title()} High-Pass Filter & Reconstruction"
        purpose = (
            "Attenuates low-frequency background illumination while preserving high-frequency edges "
            "and fine textures, then reconstructs via Inverse FFT."
        )
        applicability = "edge_or_mask"
    else:
        recon_vis = np.clip(reconstructed, 0, 255).astype(np.uint8)
        title = f"{filter_type.title()} Low-Pass Filter & Reconstruction"
        purpose = (
            "Retains low-frequency smooth structures inside the cutoff radius and suppresses high-frequency "
            "detail/noise before reconstructing via Inverse FFT."
        )
        applicability = "reconstruction"

    out_bgr = cv2.cvtColor(recon_vis, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_energy = float(np.sum(np.abs(fshift) ** 2))
    retained_energy = float(np.sum(np.abs(filtered_shift) ** 2))
    retained_pct = (retained_energy / max(1e-9, total_energy)) * 100.0

    return out_bgr, spectrum_bgr, {
        "operation": f"frequency_{mode.lower()}",
        "title": title,
        "purpose": purpose,
        "processing_time_ms": round(elapsed_ms, 3),
        "filter_type": filter_type.lower(),
        "cutoff_ratio": round(cutoff_ratio, 3),
        "cutoff_radius_px": round(cutoff_px, 1),
        "retained_spectral_energy_pct": round(retained_pct, 2),
        "metric_applicability": applicability,
    }


def fft_reconstruction_demo(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Full-spectrum FFT -> IFFT round-trip reconstruction demonstrating numerical invertibility."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    spectrum_bgr = _spectrum_to_bgr(fshift)
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(fshift)))
    recon_u8 = np.clip(np.round(recon), 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_bgr, spectrum_bgr, {
        "operation": "fft_reconstruction",
        "title": "Frequency-Domain Inverse FFT Reconstruction",
        "purpose": (
            "Transforms the image to the complex frequency domain and applies the exact inverse 2D FFT "
            "(preserving both magnitude and phase) to verify lossless spatial reconstruction."
        ),
        "processing_time_ms": round(elapsed_ms, 3),
        "retained_spectral_energy_pct": 100.0,
        "metric_applicability": "reconstruction",
    }


def compression_demo(
    bgr: np.ndarray,
    method: str = "jpeg_dct",
    keep_percent: float = 10.0,
    jpeg_quality: int = 35,
) -> Tuple[np.ndarray, np.ndarray | None, Dict[str, Any]]:
    """
    Demonstrate image compression via either:
    1) 'fft_threshold': Spectral magnitude thresholding (retaining top keep_percent % of 2D FFT coefficients)
    2) 'jpeg_dct': Real DCT-based JPEG encoding/decoding at given quality factor.
    """
    t0 = time.perf_counter()
    raw_bytes_uncompressed = int(bgr.size)  # H * W * C bytes in uncompressed 8-bit raw buffer
    _, png_buf = cv2.imencode(".png", bgr)
    png_size_bytes = int(len(png_buf))

    if method.lower() == "fft_threshold":
        keep_pct = max(0.5, min(95.0, float(keep_percent)))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fshift = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.abs(fshift)
        thresh = np.percentile(mag, 100.0 - keep_pct)
        sparse_shift = fshift * (mag >= thresh)
        kept_count = int(np.sum(mag >= thresh))
        total_coeffs = int(mag.size)
        recon = np.real(np.fft.ifft2(np.fft.ifftshift(sparse_shift)))
        recon_u8 = np.clip(recon, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2BGR)
        spectrum_bgr = _spectrum_to_bgr(sparse_shift)

        # Theoretical sparse coefficient ratio (100 / keep_pct)
        sparse_ratio = round(total_coeffs / max(1, kept_count), 2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, spectrum_bgr, {
            "operation": "compression_fft",
            "title": f"FFT Spectral Coefficient Compression (Top {keep_pct:.1f}%)",
            "purpose": (
                "Discards low-energy Fourier coefficients below an energy threshold and reconstructs via Inverse FFT, "
                "demonstrating energy compaction in the frequency domain."
            ),
            "processing_time_ms": round(elapsed_ms, 3),
            "kept_coefficients": kept_count,
            "total_coefficients": total_coeffs,
            "retained_pct": round((kept_count / max(1, total_coeffs)) * 100.0, 2),
            "compression_ratio": sparse_ratio,
            "raw_size_kb": round(gray.size / 1024.0, 2),
            "compressed_size_kb": round((kept_count * 4) / 1024.0, 2),  # 4 bytes per retained sparse entry estimate
            "metric_applicability": "compression",
        }

    # Default: Real DCT-based JPEG Compression
    q = max(5, min(95, int(jpeg_quality)))
    ok, jpg_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG compression encoding failed.")
    compressed_bytes = int(len(jpg_buf))
    decoded_bgr = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    raw_ratio = round(raw_bytes_uncompressed / max(1, compressed_bytes), 2)
    png_ratio = round(png_size_bytes / max(1, compressed_bytes), 2)

    return decoded_bgr, None, {
        "operation": "compression_jpeg",
        "title": f"DCT-Based JPEG Compression (Quality = {q})",
        "purpose": (
            "Applies 8x8 Block Discrete Cosine Transform (DCT), psychovisual quantization, and Huffman entropy coding "
            "to trade imperceptible high-frequency detail for substantial byte-size reduction."
        ),
        "processing_time_ms": round(elapsed_ms, 3),
        "jpeg_quality": q,
        "raw_size_kb": round(raw_bytes_uncompressed / 1024.0, 2),
        "png_size_kb": round(png_size_bytes / 1024.0, 2),
        "compressed_size_kb": round(compressed_bytes / 1024.0, 2),
        "compression_ratio": raw_ratio,
        "compression_ratio_vs_png": png_ratio,
        "space_saving_pct": round((1.0 - compressed_bytes / max(1, raw_bytes_uncompressed)) * 100.0, 2),
        "metric_applicability": "compression",
    }
