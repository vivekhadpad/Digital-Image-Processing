"""Module 6 (Backend): Spatial Domain Smoothing & Noise Filtering."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def _odd(ksize: int, lo: int = 3, hi: int = 25) -> int:
    k = max(lo, min(hi, int(ksize)))
    return k if k % 2 == 1 else k + 1


def mean_filter(bgr: np.ndarray, ksize: int = 5) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply uniform box (averaging) convolution kernel."""
    t0 = time.perf_counter()
    k = _odd(ksize)
    out = cv2.blur(bgr, (k, k))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Mean (Box) Filter ({k}x{k})",
        "purpose": "Replaces each pixel with the unweighted average of its kxk neighborhood; fast smoothing but blurs sharp edges.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def gaussian_filter(bgr: np.ndarray, ksize: int = 5, sigma: float = 1.4) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply isotropic 2D Gaussian weighted smoothing."""
    t0 = time.perf_counter()
    k = _odd(ksize)
    sigma = max(0.2, min(10.0, float(sigma)))
    out = cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma, sigmaY=sigma)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Gaussian Filter ({k}x{k}, sigma={sigma:.1f})",
        "purpose": "Uses distance-weighted Gaussian kernel to suppress additive Gaussian noise with fewer ringing artifacts than box filtering.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def median_filter(bgr: np.ndarray, ksize: int = 5) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply non-linear order-statistic Median filtering."""
    t0 = time.perf_counter()
    k = _odd(ksize, lo=3, hi=15)
    out = cv2.medianBlur(bgr, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Median Filter ({k}x{k})",
        "purpose": "Non-linear order-statistic filter that eliminates salt-and-pepper impulse spikes while preserving step edges.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def bilateral_filter(
    bgr: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply edge-preserving Bilateral filtering combining spatial and photometric range weights."""
    t0 = time.perf_counter()
    d = max(3, min(19, int(diameter)))
    sc = max(5.0, min(200.0, float(sigma_color)))
    ss = max(5.0, min(200.0, float(sigma_space)))
    out = cv2.bilateralFilter(bgr, d=d, sigmaColor=sc, sigmaSpace=ss)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Bilateral Filter (d={d}, sigmaColor={sc:.0f}, sigmaSpace={ss:.0f})",
        "purpose": "Smooths uniform textures while blocking averaging across high-contrast boundaries, preserving crisp edges.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }
