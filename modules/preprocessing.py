"""Module 2A: Image Preprocessing Operations (Color Space, Resizing, Histograms)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


INTERPOLATION_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
    "area": cv2.INTER_AREA,
}


def compute_histogram_data(bgr: np.ndarray) -> Dict[str, Any]:
    """Compute 256-bin R, G, B, and Grayscale luminance histograms."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist_b = cv2.calcHist([bgr], [0], None, [256], [0, 256]).flatten().astype(int).tolist()
    hist_g = cv2.calcHist([bgr], [1], None, [256], [0, 256]).flatten().astype(int).tolist()
    hist_r = cv2.calcHist([bgr], [2], None, [256], [0, 256]).flatten().astype(int).tolist()
    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().astype(int).tolist()
    return {
        "bins": list(range(256)),
        "red": hist_r,
        "green": hist_g,
        "blue": hist_b,
        "luminance": hist_gray,
    }


def to_grayscale(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert BGR color image to single-channel luminance and return 3-channel gray BGR."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "operation": "rgb_to_grayscale",
        "title": "RGB to Grayscale Conversion",
        "purpose": "Reduces 3-channel color information into a single 8-bit luminance plane (Y = 0.299R + 0.587G + 0.114B).",
        "processing_time_ms": round(elapsed_ms, 3),
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
        "histogram": compute_histogram_data(out),
        "metric_applicability": "grayscale",
    }
    return out, info


def to_hsv(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Convert BGR image to HSV color space.

    Returns a clean visual representation (H, S, V stacked/colorized panel or HSV bytes as BGR)
    alongside exact H/S/V statistics.
    """
    t0 = time.perf_counter()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Create an informative 3-band HSV channel comparison composite (Hue colormap, Saturation, Value)
    # plus raw HSV-encoded image; use a clean horizontal 3-panel visual so users see H, S, V clearly.
    h_vis = cv2.applyColorMap((h_ch.astype(np.float32) * (255.0 / 179.0)).astype(np.uint8), cv2.COLORMAP_HSV)
    s_vis = cv2.cvtColor(s_ch, cv2.COLOR_GRAY2BGR)
    v_vis = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2BGR)

    target_h, target_w = bgr.shape[:2]
    panel_w = max(1, target_w // 3)
    h_panel = cv2.resize(h_vis, (panel_w, target_h), interpolation=cv2.INTER_AREA)
    s_panel = cv2.resize(s_vis, (panel_w, target_h), interpolation=cv2.INTER_AREA)
    v_panel = cv2.resize(v_vis, (target_w - 2 * panel_w, target_h), interpolation=cv2.INTER_AREA)
    composite = np.hstack([h_panel, s_panel, v_panel])

    # Label the three HSV bands cleanly
    font = cv2.FONT_HERSHEY_SIMPLEX
    for label, x_pos in [("H (Hue)", 12), ("S (Saturation)", panel_w + 12), ("V (Value)", 2 * panel_w + 12)]:
        cv2.putText(composite, label, (x_pos, 28), font, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(composite, label, (x_pos, 28), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "operation": "rgb_to_hsv",
        "title": "RGB to HSV Color Space Decomposition",
        "purpose": "Separates chromatic Hue and Saturation from achromatic Value (brightness), enabling illumination-robust analysis. Output shows H, S, and V channels side by side.",
        "processing_time_ms": round(elapsed_ms, 3),
        "hue_mean_deg": round(float(h_ch.mean()) * 2.0, 2),
        "saturation_mean": round(float(s_ch.mean()), 2),
        "value_mean": round(float(v_ch.mean()), 2),
        "histogram": compute_histogram_data(hsv),
        "metric_applicability": "transform_non_spatial",
    }
    return composite, info


def resize_image(
    bgr: np.ndarray,
    width: int,
    height: int,
    interpolation: str = "bilinear",
    keep_aspect: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resize image using selected interpolation kernel."""
    t0 = time.perf_counter()
    orig_h, orig_w = bgr.shape[:2]
    width = max(16, min(4096, int(width)))
    height = max(16, min(4096, int(height)))

    if keep_aspect:
        scale = min(width / float(orig_w), height / float(orig_h))
        width = max(16, int(round(orig_w * scale)))
        height = max(16, int(round(orig_h * scale)))

    interp_flag = INTERPOLATION_MAP.get(interpolation.lower(), cv2.INTER_LINEAR)
    resized = cv2.resize(bgr, (width, height), interpolation=interp_flag)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "operation": "resize",
        "title": f"Image Resizing ({interpolation.title()})",
        "purpose": "Resamples spatial resolution to standardize model input dimensions or reduce computational cost.",
        "processing_time_ms": round(elapsed_ms, 3),
        "original_dimensions": f"{orig_w}x{orig_h}",
        "new_dimensions": f"{width}x{height}",
        "interpolation": interpolation,
        "keep_aspect": keep_aspect,
        "histogram": compute_histogram_data(resized),
        "metric_applicability": "resize",
    }
    return resized, info


def generate_histogram_overview(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute full RGB + luminance histograms and return original image with histogram payload."""
    t0 = time.perf_counter()
    hist = compute_histogram_data(bgr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    info = {
        "operation": "histogram",
        "title": "Intensity & Color Histogram Analysis",
        "purpose": "Measures tonal and color frequency distribution across intensity levels 0–255 to diagnose underexposure, clipping, or low contrast.",
        "processing_time_ms": round(elapsed_ms, 3),
        "min_intensity": int(gray.min()),
        "max_intensity": int(gray.max()),
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
        "histogram": hist,
        "metric_applicability": "identical",
    }
    return bgr.copy(), info
