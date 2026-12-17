"""Module 4 (Backend): Image Enhancement & Histogram Processing."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def convert_to_grayscale(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert BGR image to 8-bit luminance (Y = 0.299R + 0.587G + 0.114B) returned as 3-channel gray BGR."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": "Grayscale Conversion",
        "purpose": "Projects 3-channel RGB color onto a single perceptual luminance channel using ITU-R BT.601 weights.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "grayscale",
    }


def adjust_brightness(bgr: np.ndarray, beta: int = 25) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Shift pixel intensity linearly by additive offset beta in [-120, 120] with [0, 255] saturation."""
    t0 = time.perf_counter()
    beta = max(-120, min(120, int(beta)))
    out = np.clip(bgr.astype(np.int16) + beta, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Brightness Adjustment (beta={beta:+d})",
        "purpose": "Applies a uniform additive intensity shift g(x,y) = f(x,y) + beta to brighten or darken exposure.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def adjust_contrast(bgr: np.ndarray, alpha: float = 1.35) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Scale pixel contrast around mid-gray (128) or zero via linear gain alpha."""
    t0 = time.perf_counter()
    alpha = max(0.2, min(3.0, float(alpha)))
    # Center around 128 so contrast stretching preserves average brightness
    out = np.clip((bgr.astype(np.float32) - 128.0) * alpha + 128.0, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Contrast Adjustment (alpha={alpha:.2f})",
        "purpose": "Expands or compresses tonal separation around mid-gray (128) using linear gain scaling.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def global_histogram_equalization(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Equalize luminance histogram in YCrCb space so hue and saturation remain natural."""
    t0 = time.perf_counter()
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    out = cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": "Global Histogram Equalization (YCrCb)",
        "purpose": "Flattens the cumulative distribution function (CDF) of luminance Y to maximize global dynamic range without distorting colors.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def clahe_enhancement(bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to the luminance channel."""
    t0 = time.perf_counter()
    clip = max(0.5, min(10.0, float(clip_limit)))
    tile = max(4, min(16, int(tile_size)))
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    y_clahe = clahe.apply(y)
    out = cv2.cvtColor(cv2.merge([y_clahe, cr, cb]), cv2.COLOR_YCrCb2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"CLAHE (clip={clip:.1f}, grid={tile}x{tile})",
        "purpose": "Enhances local contrast within contextual tiles while clipping histogram peaks to prevent noise over-amplification.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def gamma_correction(bgr: np.ndarray, gamma: float = 1.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply non-linear power-law transformation s = 255 * (r / 255)^(1 / gamma)."""
    t0 = time.perf_counter()
    gamma = max(0.2, min(3.5, float(gamma)))
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(bgr, table)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Gamma Correction (gamma={gamma:.2f})",
        "purpose": "Uses a power-law lookup table to selectively lift shadow detail (gamma > 1) or compress highlights (gamma < 1).",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }
