"""Module 12 (Backend): Color, Segmented Shape (with Extent & Solidity), and GLCM Texture Features."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_features(
    bgr: np.ndarray,
    bins: int = 16,
    max_dim_for_glcm: int = 512,
    return_overlay: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray | None]:
    """
    Extract Color (RGB, HSV, Histograms), Shape (Contour Area, Perimeter, Aspect Ratio,
    Circularity, Bounding Box, Extent, Solidity), and GLCM Texture (Contrast, Homogeneity,
    Energy, Correlation) features.

    Note on segmentation dependency:
      - Color & GLCM texture features are global photometric/spatial-co-occurrence descriptors
        computed directly on the RGB/HSV/grayscale planes without segmentation.
      - Shape features inherently require foreground/background segmentation (here via Otsu's
        thresholding + connected contour extraction) to define closed object boundaries.
    """
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim_for_glcm:
        scale = max_dim_for_glcm / float(max(h, w))
        work = cv2.resize(
            bgr,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = bgr.copy()

    wh, ww = work.shape[:2]
    total_px = float(wh * ww)

    # 1. Color Features (RGB stats, HSV stats, 16-bin Color Histograms)
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    mean_r, mean_g, mean_b = [round(float(x), 3) for x in rgb.mean(axis=(0, 1))]
    std_r, std_g, std_b = [round(float(x), 3) for x in rgb.std(axis=(0, 1))]

    hist_r = [round(float(v / total_px), 5) for v in cv2.calcHist([rgb], [0], None, [bins], [0, 256]).flatten()]
    hist_g = [round(float(v / total_px), 5) for v in cv2.calcHist([rgb], [1], None, [bins], [0, 256]).flatten()]
    hist_b = [round(float(v / total_px), 5) for v in cv2.calcHist([rgb], [2], None, [bins], [0, 256]).flatten()]

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    rg = rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32)
    yb = 0.5 * (rgb[:, :, 0].astype(np.float32) + rgb[:, :, 1].astype(np.float32)) - rgb[:, :, 2].astype(np.float32)
    colorfulness = round(
        float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),
        3,
    )

    color_features = {
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
        "hsv_hue_mean_deg": round(float(h_ch.mean()) * 2.0, 3),
        "hsv_sat_mean": round(float(s_ch.mean()), 3),
        "hsv_val_mean": round(float(v_ch.mean()), 3),
        "hsv_hue_std_deg": round(float(h_ch.std()) * 2.0, 3),
        "hsv_sat_std": round(float(s_ch.std()), 3),
        "hsv_val_std": round(float(v_ch.std()), 3),
        "colorfulness_index": colorfulness,
    }

    # 2. Shape Features (Requires Otsu Segmentation -> Contours -> Geometry)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(otsu > 0) > 0.72:
        otsu = cv2.bitwise_not(otsu)

    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 25.0]
    overlay = work.copy() if return_overlay else None

    if valid_contours:
        largest = max(valid_contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        bx, by, bw, bh = cv2.boundingRect(largest)
        bbox_area = float(max(1, bw * bh))
        hull = cv2.convexHull(largest)
        hull_area = float(max(1.0, cv2.contourArea(hull)))

        aspect_ratio = round(bw / float(max(1, bh)), 4)
        circularity = round(min(1.0, (4.0 * math.pi * area) / max(1e-6, perimeter ** 2)), 4)
        extent = round(min(1.0, area / bbox_area), 4)
        solidity = round(min(1.0, area / hull_area), 4)
        area_pct = round((area / total_px) * 100.0, 3)

        if overlay is not None:
            cv2.drawContours(overlay, valid_contours, -1, (16, 185, 129), 1)
            cv2.drawContours(overlay, [largest], -1, (56, 189, 248), 2)
            cv2.drawContours(overlay, [hull], -1, (244, 114, 182), 1)
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (250, 204, 21), 2)
    else:
        area = perimeter = aspect_ratio = circularity = extent = solidity = area_pct = 0.0
        bx = by = bw = bh = 0

    shape_features = {
        "contour_count": int(len(valid_contours)),
        "contour_area_px": round(area, 2),
        "contour_area_pct": area_pct,
        "contour_perimeter_px": round(perimeter, 2),
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "extent": extent,
        "solidity": solidity,
        "bbox_x": int(bx),
        "bbox_y": int(by),
        "bbox_width": int(bw),
        "bbox_height": int(bh),
    }

    # 3. Texture Features (32-level quantized GLCM averaged across 4 angles, distances 1 & 3)
    quantized = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=32,
        symmetric=True,
        normed=True,
    )
    lap_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
    edges = cv2.Canny(blur, 60, 160)
    edge_density = round(float(np.mean(edges > 0) * 100.0), 3)

    texture_features = {
        "glcm_contrast": round(float(graycoprops(glcm, "contrast").mean()), 4),
        "glcm_homogeneity": round(float(graycoprops(glcm, "homogeneity").mean()), 4),
        "glcm_energy": round(float(graycoprops(glcm, "energy").mean()), 4),
        "glcm_correlation": round(float(graycoprops(glcm, "correlation").mean()), 4),
        "glcm_dissimilarity": round(float(graycoprops(glcm, "dissimilarity").mean()), 4),
        "laplacian_variance": lap_var,
        "canny_edge_density_pct": edge_density,
    }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    flat: Dict[str, Any] = {}
    flat.update(color_features)
    flat.update(shape_features)
    flat.update(texture_features)

    bundle = {
        "processing_time_ms": round(elapsed_ms, 3),
        "analysis_dimensions": f"{ww}x{wh}",
        "color": color_features,
        "shape": shape_features,
        "texture": texture_features,
        "color_histogram_16bin": {
            "bins": [f"{i * 16}-{(i + 1) * 16 - 1}" for i in range(bins)],
            "red": hist_r,
            "green": hist_g,
            "blue": hist_b,
        },
        "flat": flat,
    }
    return bundle, overlay


def feature_vector_from_flat(flat: Dict[str, Any], keys: List[str] | None = None) -> np.ndarray:
    """Convert flat feature dictionary into a deterministic float64 NumPy vector."""
    ordered_keys = keys or [
        "mean_r", "mean_g", "mean_b",
        "std_r", "std_g", "std_b",
        "hsv_hue_mean_deg", "hsv_sat_mean", "hsv_val_mean",
        "hsv_hue_std_deg", "hsv_sat_std", "hsv_val_std",
        "colorfulness_index",
        "contour_count", "contour_area_pct", "contour_perimeter_px",
        "aspect_ratio", "circularity", "extent", "solidity",
        "glcm_contrast", "glcm_homogeneity", "glcm_energy",
        "glcm_correlation", "glcm_dissimilarity",
        "laplacian_variance", "canny_edge_density_pct",
    ]
    return np.array([float(flat.get(k, 0.0)) for k in ordered_keys], dtype=np.float64)
