# Image thresholding and segmentation methods

import time
import cv2
import numpy as np


def global_threshold(bgr, threshold=128):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t_val = max(0, min(255, int(threshold)))
    _, mask = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    fg_pct = round(float(np.mean(mask > 0) * 100.0), 2)
    return out, {
        "algorithm": f"Global Thresholding (T={t_val})",
        "purpose": "Turns pixels brighter than T white (255) and darker pixels black (0).",
        "formula": "g(x,y) = 255 if f(x,y) > T else 0",
        "foreground_pct": fg_pct,
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def binary_threshold(bgr, threshold=127):
    return global_threshold(bgr, threshold=threshold)


def inverse_binary_threshold(bgr, threshold=127):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t_val = max(0, min(255, int(threshold)))
    _, mask = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY_INV)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    fg_pct = round(float(np.mean(mask > 0) * 100.0), 2)
    return out, {
        "algorithm": f"Inverse Binary Thresholding (T={t_val})",
        "purpose": "Flips foreground and background so dark objects become white on black.",
        "formula": "g(x,y) = 0 if f(x,y) > T else 255",
        "foreground_pct": fg_pct,
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def otsu_threshold(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    opt_t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    fg_pct = round(float(np.mean(mask > 0) * 100.0), 2)
    return out, {
        "algorithm": f"Otsu Automatic Thresholding (Optimal T={int(opt_t)})",
        "purpose": "Finds the best global threshold T automatically from the image histogram.",
        "optimal_threshold": int(opt_t),
        "foreground_pct": fg_pct,
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def adaptive_mean_threshold(bgr, block_size=15, c_val=4):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bs = max(3, min(51, int(block_size)))
    if bs % 2 == 0:
        bs += 1
    c_int = max(-30, min(30, int(c_val)))

    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c_int)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Adaptive Mean Thresholding (block={bs}, C={c_int})",
        "purpose": "Computes a separate local threshold from each window's average to handle uneven lighting.",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def adaptive_gaussian_threshold(bgr, block_size=15, c_val=4):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bs = max(3, min(51, int(block_size)))
    if bs % 2 == 0:
        bs += 1
    c_int = max(-30, min(30, int(c_val)))

    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c_int)
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Adaptive Gaussian Thresholding (block={bs}, C={c_int})",
        "purpose": "Uses Gaussian-weighted local thresholds for cleaner outlines under shadows.",
        "foreground_pct": round(float(np.mean(mask > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
