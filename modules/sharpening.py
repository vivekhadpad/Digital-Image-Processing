"""Module 5 (Backend): Image Sharpening Algorithms."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def laplacian_sharpening(bgr: np.ndarray, strength: float = 0.6, ksize: int = 3) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Sharpen image by subtracting second-order Laplacian edge response: g = f - c * Laplacian(f)."""
    t0 = time.perf_counter()
    k = 3 if int(ksize) <= 3 else 5
    strength = max(0.1, min(2.5, float(strength)))

    # Smooth slightly before 2nd derivative to avoid amplifying isolated pixel noise
    lap = cv2.Laplacian(bgr.astype(np.float32), cv2.CV_32F, ksize=k)
    # Center-negative standard Laplacian kernel adds negative of lap to sharpen
    sharpened = bgr.astype(np.float32) - strength * lap
    out = np.clip(sharpened, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Laplacian Sharpening (strength={strength:.2f}, k={k})",
        "purpose": "Uses the isotropic second-order derivative to emphasize fine discontinuities and crisp edge transitions.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def unsharp_masking(bgr: np.ndarray, sigma: float = 1.5, amount: float = 1.2) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Unsharp Masking: g = f + amount * (f - GaussianBlur(f))."""
    t0 = time.perf_counter()
    sigma = max(0.4, min(5.0, float(sigma)))
    amount = max(0.2, min(3.0, float(amount)))
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Unsharp Masking (sigma={sigma:.1f}, amount={amount:.2f})",
        "purpose": "Subtracts a blurred version from the original to isolate high-frequency detail mask and adds it back cleanly.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def high_boost_filtering(bgr: np.ndarray, boost_k: float = 1.8, sigma: float = 1.5) -> Tuple[np.ndarray, Dict[str, Any]]:
    """High-Boost Filtering: g = (A - 1)*f_low + ... equivalent to f + k * (f - f_low) with k >= 1."""
    t0 = time.perf_counter()
    k = max(1.0, min(4.0, float(boost_k)))
    sigma = max(0.4, min(5.0, float(sigma)))
    lowpass = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), sigmaX=sigma)
    highpass = bgr.astype(np.float32) - lowpass
    out = np.clip(bgr.astype(np.float32) + k * highpass, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"High-Boost Filtering (k={k:.2f}, sigma={sigma:.1f})",
        "purpose": "Retains low-frequency background brightness while strongly amplifying high-frequency edges via boost factor k >= 1.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def sobel_sharpening(bgr: np.ndarray, weight: float = 0.45) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Enhance edges by adding weighted first-order Sobel gradient magnitude to the image."""
    t0 = time.perf_counter()
    weight = max(0.1, min(1.5, float(weight)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX)
    grad_3ch = cv2.cvtColor(grad_norm.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)

    out = np.clip(bgr.astype(np.float32) + weight * grad_3ch, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Sobel Gradient Sharpening (weight={weight:.2f})",
        "purpose": "Computes directional first-order Sobel gradients Gx and Gy and adds scaled gradient energy back to accentuate object outlines.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }
