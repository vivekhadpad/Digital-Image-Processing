"""Module 10 (Backend): Edge Detection Operators (Sobel, Prewitt, Roberts, Laplacian, Canny)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def sobel_edges(bgr: np.ndarray, ksize: int = 3) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute first-order Sobel gradient magnitude sqrt(Gx^2 + Gy^2)."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = 3 if int(ksize) <= 3 else (5 if int(ksize) <= 5 else 7)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Sobel Edge Operator (k={k}x{k})",
        "purpose": "Computes smoothed horizontal and vertical spatial derivatives using weighted 3x3/5x5 kernels.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def prewitt_edges(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute Prewitt first-order gradient magnitude using 3x3 uniform derivative kernels."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": "Prewitt Edge Operator (3x3)",
        "purpose": "Approximates first derivatives with equal neighbor weights along horizontal and vertical axes.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def roberts_edges(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute Roberts Cross diagonal gradient magnitude using 2x2 kernels."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": "Roberts Cross Operator (2x2)",
        "purpose": "Estimates diagonal intensity differences via compact 2x2 kernels; highly sensitive to fine edges and noise.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def laplacian_edges(bgr: np.ndarray, ksize: int = 3, blur_first: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute second-order Laplacian zero-crossing / magnitude edge map (LoG when smoothed)."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if blur_first:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = 3 if int(ksize) <= 3 else 5
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    abs_lap = np.abs(lap)
    lap_u8 = cv2.normalize(abs_lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(lap_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Laplacian Edge Operator (k={k}, LoG={blur_first})",
        "purpose": "Isotropic second-order derivative operator highlighting rapid intensity curvature in all directions.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def canny_edges(
    bgr: np.ndarray,
    low_thresh: int = 60,
    high_thresh: int = 160,
    sigma: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Multi-stage Canny edge detector with Gaussian smoothing, NMS, and hysteresis linking."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), sigmaX=max(0.4, float(sigma)))
    t1 = max(5, min(240, int(low_thresh)))
    t2 = max(t1 + 5, min(255, int(high_thresh)))
    edges = cv2.Canny(blur, t1, t2)
    out = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Canny Edge Detection (T_low={t1}, T_high={t2}, sigma={sigma:.1f})",
        "purpose": "Produces thin 1-pixel continuous contours via gradient non-maximum suppression and dual-threshold hysteresis.",
        "edge_density_pct": round(float(np.mean(edges > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
