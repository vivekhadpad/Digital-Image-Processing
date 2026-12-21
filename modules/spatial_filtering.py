# Spatial domain smoothing and noise reduction filters

import time
import cv2


def _make_odd(ksize, min_val=3, max_val=25):
    k = max(min_val, min(max_val, int(ksize)))
    if k % 2 == 0:
        k += 1
    return k


def mean_filter(bgr, ksize=5):
    start = time.perf_counter()
    k = _make_odd(ksize)
    out = cv2.blur(bgr, (k, k))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Mean (Box) Filter ({k}x{k})",
        "purpose": "Replaces each pixel with the simple average of its neighbors to smooth noise.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def gaussian_filter(bgr, ksize=5, sigma=1.4):
    start = time.perf_counter()
    k = _make_odd(ksize)
    sigma = max(0.2, min(10.0, float(sigma)))
    out = cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma, sigmaY=sigma)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Gaussian Filter ({k}x{k}, sigma={sigma:.1f})",
        "purpose": "Blurs using bell-shaped weights so center pixels count more than outer ones.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def median_filter(bgr, ksize=5):
    start = time.perf_counter()
    k = _make_odd(ksize, min_val=3, max_val=15)
    out = cv2.medianBlur(bgr, k)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Median Filter ({k}x{k})",
        "purpose": "Picks the middle value in the window; removes salt-and-pepper noise without smearing edges.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }


def bilateral_filter(bgr, diameter=9, sigma_color=75.0, sigma_space=75.0):
    start = time.perf_counter()
    d = max(3, min(19, int(diameter)))
    sc = max(5.0, min(200.0, float(sigma_color)))
    ss = max(5.0, min(200.0, float(sigma_space)))
    out = cv2.bilateralFilter(bgr, d=d, sigmaColor=sc, sigmaSpace=ss)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Bilateral Filter (d={d}, sigmaColor={sc:.0f}, sigmaSpace={ss:.0f})",
        "purpose": "Smooths flat regions while keeping sharp edges intact by checking both distance and color similarity.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "restoration_smoothing",
    }
