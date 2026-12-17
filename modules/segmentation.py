"""Module 9 (Backend): Image Thresholding & Segmentation Algorithms."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def global_threshold(bgr: np.ndarray, threshold: int = 128) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply global intensity thresholding: pixels > T become 255, else 0."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t_val = max(0, min(255, int(threshold)))
    _, mask = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Global Thresholding (T={t_val})",
        "purpose": "Partitions luminance into foreground and background using a single image-wide threshold T.",
        "formula": "g(x,y) = 255 if f(x,y) > T else 0",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def binary_threshold(bgr: np.ndarray, threshold: int = 127) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Standard binary thresholding."""
    return global_threshold(bgr, threshold=threshold)


def inverse_binary_threshold(bgr: np.ndarray, threshold: int = 127) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Inverse binary thresholding: pixels > T become 0, else 255."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t_val = max(0, min(255, int(threshold)))
    _, mask = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY_INV)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Inverse Binary Thresholding (T={t_val})",
        "purpose": "Inverts foreground/background assignment, useful for isolating dark objects on bright backgrounds.",
        "formula": "g(x,y) = 0 if f(x,y) > T else 255",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def otsu_threshold(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Otsu's automatic thresholding maximizing between-class variance."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    opt_t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Otsu Automatic Thresholding (Optimal T={int(opt_t)})",
        "purpose": "Automatically selects the threshold maximizing between-class variance sigma_B^2(T) of the bimodal intensity histogram.",
        "optimal_threshold": int(opt_t),
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def adaptive_mean_threshold(bgr: np.ndarray, block_size: int = 15, c_val: int = 4) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Adaptive local thresholding using unweighted neighborhood mean minus constant C."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bs = max(3, min(51, int(block_size)))
    if bs % 2 == 0:
        bs += 1
    c_int = max(-30, min(30, int(c_val)))
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c_int)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Adaptive Mean Thresholding (block={bs}, C={c_int})",
        "purpose": "Computes a per-pixel local threshold from the mean of a bxb window minus C, handling uneven lighting.",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def adaptive_gaussian_threshold(bgr: np.ndarray, block_size: int = 15, c_val: int = 4) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Adaptive local thresholding using Gaussian-weighted neighborhood mean minus constant C."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bs = max(3, min(51, int(block_size)))
    if bs % 2 == 0:
        bs += 1
    c_int = max(-30, min(30, int(c_val)))
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c_int)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Adaptive Gaussian Thresholding (block={bs}, C={c_int})",
        "purpose": "Weights nearby pixels more heavily via a Gaussian window to produce cleaner local boundaries under shadows.",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
