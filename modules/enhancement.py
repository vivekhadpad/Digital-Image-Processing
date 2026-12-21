# Image enhancement and histogram operations

import time
import cv2
import numpy as np


def convert_to_grayscale(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Convert back to 3 channels so it displays cleanly side-by-side
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": "Grayscale Conversion",
        "purpose": "Converts color RGB into a single brightness image using standard luminance weights.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "grayscale",
    }


def adjust_brightness(bgr, beta=25):
    start = time.perf_counter()
    beta = max(-120, min(120, int(beta)))
    # Use int16 before clipping so values don't wrap around 255
    shifted = bgr.astype(np.int16) + beta
    out = np.clip(shifted, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Brightness Adjustment (beta={beta:+d})",
        "purpose": "Adds or subtracts a constant value to make the whole image brighter or darker.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def adjust_contrast(bgr, alpha=1.35):
    start = time.perf_counter()
    alpha = max(0.2, min(3.0, float(alpha)))
    # Stretch pixel values around mid-gray (128)
    scaled = (bgr.astype(np.float32) - 128.0) * alpha + 128.0
    out = np.clip(scaled, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Contrast Adjustment (alpha={alpha:.2f})",
        "purpose": "Increases or decreases the difference between dark and bright regions.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def global_histogram_equalization(bgr):
    start = time.perf_counter()
    # Equalize only Y (brightness) in YCrCb so colors don't get distorted
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    merged = cv2.merge([y_eq, cr, cb])
    out = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": "Global Histogram Equalization (YCrCb)",
        "purpose": "Spreads brightness across the full 0-255 range without changing color hues.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def clahe_enhancement(bgr, clip_limit=2.0, tile_size=8):
    start = time.perf_counter()
    clip = max(0.5, min(10.0, float(clip_limit)))
    tile = max(4, min(16, int(tile_size)))

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    y_clahe = clahe.apply(y)
    out = cv2.cvtColor(cv2.merge([y_clahe, cr, cb]), cv2.COLOR_YCrCb2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"CLAHE (clip={clip:.1f}, grid={tile}x{tile})",
        "purpose": "Improves local contrast in small tiles while limiting noise amplification.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }


def gamma_correction(bgr, gamma=1.0):
    start = time.perf_counter()
    gamma = max(0.2, min(3.5, float(gamma)))
    inv_gamma = 1.0 / gamma

    # Build a 256-entry lookup table for fast power-law mapping
    table = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        table[i] = int(round(((i / 255.0) ** inv_gamma) * 255.0))

    out = cv2.LUT(bgr, table)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Gamma Correction (gamma={gamma:.2f})",
        "purpose": "Adjusts midtone brightness nonlinearly (gamma > 1 brightens shadows, < 1 darkens).",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "enhancement",
    }
