"""Quantitative image quality, sharpness, edge strength, and performance metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric


METRIC_GUIDANCE: Dict[str, str] = {
    "enhancement": (
        "MSE, PSNR, and SSIM quantify pixel and structural deviation from the original. "
        "Intentional contrast/brightness/equalization shifts reduce PSNR/SSIM even as visual contrast improves."
    ),
    "restoration_smoothing": (
        "MSE, PSNR, SSIM, and Variance of Laplacian directly evaluate smoothing/denoising tradeoffs between noise removal and edge sharpness."
    ),
    "sharpening": (
        "Sharpness (Variance of Laplacian) and Edge Strength should increase relative to the original image."
    ),
    "compression": (
        "Compression Ratio, Compressed File Size, MSE, PSNR, and SSIM capture the rate–distortion tradeoff."
    ),
    "reconstruction": (
        "MSE, PSNR, and SSIM verify inverse-transform reconstruction fidelity against the original luminance plane."
    ),
    "grayscale": (
        "Output is single-plane luminance; PSNR and SSIM are evaluated against the original luminance channel."
    ),
    "resize": (
        "Output spatial grid differs from original, so pixel-aligned MSE/PSNR/SSIM are N/A; compare dimensions, sharpness, and latency."
    ),
    "edge_or_mask": (
        "Edge maps and binary segmentation masks represent structural boundaries rather than photometric reconstructions; "
        "pixel-level PSNR/SSIM against RGB input are N/A. Inspect edge strength, foreground coverage, and latency."
    ),
    "transform_non_spatial": (
        "Output visualizes a frequency magnitude spectrum or wavelet sub-band decomposition rather than a spatially aligned image; MSE/PSNR/SSIM are N/A."
    ),
    "identical": "Input and output images share identical spatial dimensions.",
}


def compute_sharpness_and_edge_strength(bgr: np.ndarray) -> Dict[str, float]:
    """Compute Variance of Laplacian (sharpness) and mean Sobel gradient magnitude (edge strength)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    return {
        "sharpness_laplacian_var": round(lap_var, 3),
        "edge_strength_sobel": round(edge_strength, 3),
    }


def compute_evaluation_metrics(
    original_bgr: np.ndarray,
    processed_bgr: np.ndarray,
    processing_time_ms: float,
    applicability: str = "enhancement",
    original_size_kb: Optional[float] = None,
    compressed_size_kb: Optional[float] = None,
    compression_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate MSE, PSNR, SSIM (when applicable), sharpness, edge strength, dimensions, and latency."""
    oh, ow = original_bgr.shape[:2]
    oc = original_bgr.shape[2] if original_bgr.ndim == 3 else 1
    ph, pw = processed_bgr.shape[:2]
    pc = processed_bgr.shape[2] if processed_bgr.ndim == 3 else 1

    mse_val: Optional[float] = None
    psnr_val: Optional[float | str] = None
    ssim_val: Optional[float] = None

    same_shape = (oh == ph) and (ow == pw)
    if same_shape and applicability in {
        "enhancement",
        "restoration_smoothing",
        "sharpening",
        "compression",
        "reconstruction",
        "grayscale",
        "identical",
    }:
        is_gray_out = np.array_equal(processed_bgr[:, :, 0], processed_bgr[:, :, 1])
        if applicability in {"grayscale", "reconstruction"} or (applicability == "compression" and is_gray_out):
            ref = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
            test = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)
            channel_axis = None
        else:
            ref = original_bgr
            test = processed_bgr
            channel_axis = 2

        diff = ref.astype(np.float64) - test.astype(np.float64)
        mse = float(np.mean(diff ** 2))
        mse_val = round(mse, 4)
        psnr_val = "Infinity (Exact)" if mse <= 1e-12 else round(10.0 * math.log10((255.0 ** 2) / mse), 3)

        min_side = min(ref.shape[0], ref.shape[1])
        win_size = min(7, min_side if min_side % 2 == 1 else max(3, min_side - 1))
        if min_side >= 7:
            ssim_val = round(
                float(ssim_metric(ref, test, data_range=255, channel_axis=channel_axis, win_size=win_size)),
                4,
            )

    orig_quality = compute_sharpness_and_edge_strength(original_bgr)
    proc_quality = compute_sharpness_and_edge_strength(processed_bgr)

    if original_size_kb is None:
        _, png_orig = cv2.imencode(".png", original_bgr)
        original_size_kb = round(len(png_orig) / 1024.0, 2)
    if compressed_size_kb is None:
        _, png_proc = cv2.imencode(".png", processed_bgr)
        compressed_size_kb = round(len(png_proc) / 1024.0, 2)

    return {
        "mse": mse_val,
        "psnr_db": psnr_val,
        "ssim": ssim_val,
        "original_sharpness": orig_quality["sharpness_laplacian_var"],
        "processed_sharpness": proc_quality["sharpness_laplacian_var"],
        "original_edge_strength": orig_quality["edge_strength_sobel"],
        "processed_edge_strength": proc_quality["edge_strength_sobel"],
        "processing_time_ms": round(float(processing_time_ms), 3),
        "original_dimensions": f"{ow}x{oh}x{oc}",
        "processed_dimensions": f"{pw}x{ph}x{pc}",
        "original_size_kb": original_size_kb,
        "processed_size_kb": compressed_size_kb,
        "compression_ratio": compression_ratio,
        "metric_applicability": applicability,
        "suitability_explanation": METRIC_GUIDANCE.get(applicability, "Metrics reported where spatially valid."),
    }
