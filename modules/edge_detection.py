# Edge detection operators (Sobel, Prewitt, Roberts, Laplacian, Canny)

import time
import cv2
import numpy as np


def sobel_edges(bgr, ksize=3):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if int(ksize) <= 3:
        k = 3
    elif int(ksize) <= 5:
        k = 5
    else:
        k = 7

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Sobel Edge Operator (k={k}x{k})",
        "purpose": "Finds horizontal and vertical brightness changes using weighted derivative kernels.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def prewitt_edges(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Standard 3x3 Prewitt masks
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)

    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": "Prewitt Edge Operator (3x3)",
        "purpose": "Detects horizontal and vertical edges with equal neighbor weights.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def roberts_edges(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 2x2 diagonal Roberts Cross masks
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)

    mag = np.sqrt(gx * gx + gy * gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": "Roberts Cross Operator (2x2)",
        "purpose": "Measures diagonal pixel differences using compact 2x2 kernels.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def laplacian_edges(bgr, ksize=3, blur_first=True):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if blur_first:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = 3 if int(ksize) <= 3 else 5

    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    lap_u8 = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = cv2.cvtColor(lap_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Laplacian Edge Operator (k={k}, LoG={blur_first})",
        "purpose": "Finds edges in all directions using second-order intensity derivatives.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }


def canny_edges(bgr, low_thresh=60, high_thresh=160, sigma=1.0):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), sigmaX=max(0.4, float(sigma)))
    t1 = max(5, min(240, int(low_thresh)))
    t2 = max(t1 + 5, min(255, int(high_thresh)))

    edges = cv2.Canny(blur, t1, t2)
    out = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Canny Edge Detection (T_low={t1}, T_high={t2}, sigma={sigma:.1f})",
        "purpose": "Finds clean 1-pixel edges using smoothing, edge thinning, and dual-threshold linking.",
        "edge_density_pct": round(float(np.mean(edges > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
