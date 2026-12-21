# Color, segmented shape, and GLCM texture feature extraction

import math
import time
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_features(bgr, bins=16, max_dim_for_glcm=512, return_overlay=True):
    start = time.perf_counter()

    # Resize large images first so GLCM and contour math stay fast
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim_for_glcm:
        scale = max_dim_for_glcm / float(max(h, w))
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        work = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        work = bgr.copy()

    wh, ww = work.shape[:2]
    total_px = float(wh * ww)

    # 1. Color features (RGB averages, standard deviations, HSV, and histograms)
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    mean_vals = rgb.mean(axis=(0, 1))
    std_vals = rgb.std(axis=(0, 1))

    hist_r_raw = cv2.calcHist([rgb], [0], None, [bins], [0, 256]).flatten()
    hist_g_raw = cv2.calcHist([rgb], [1], None, [bins], [0, 256]).flatten()
    hist_b_raw = cv2.calcHist([rgb], [2], None, [bins], [0, 256]).flatten()

    hist_r = []
    hist_g = []
    hist_b = []
    for i in range(bins):
        hist_r.append(round(float(hist_r_raw[i] / total_px), 5))
        hist_g.append(round(float(hist_g_raw[i] / total_px), 5))
        hist_b.append(round(float(hist_b_raw[i] / total_px), 5))

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Colorfulness formula (Hasler and Susstrunk)
    r_f = rgb[:, :, 0].astype(np.float32)
    g_f = rgb[:, :, 1].astype(np.float32)
    b_f = rgb[:, :, 2].astype(np.float32)
    rg = r_f - g_f
    yb = 0.5 * (r_f + g_f) - b_f
    colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)

    color_features = {
        "mean_r": round(float(mean_vals[0]), 3),
        "mean_g": round(float(mean_vals[1]), 3),
        "mean_b": round(float(mean_vals[2]), 3),
        "std_r": round(float(std_vals[0]), 3),
        "std_g": round(float(std_vals[1]), 3),
        "std_b": round(float(std_vals[2]), 3),
        "hsv_hue_mean_deg": round(float(h_ch.mean()) * 2.0, 3),
        "hsv_sat_mean": round(float(s_ch.mean()), 3),
        "hsv_val_mean": round(float(v_ch.mean()), 3),
        "hsv_hue_std_deg": round(float(h_ch.std()) * 2.0, 3),
        "hsv_sat_std": round(float(s_ch.std()), 3),
        "hsv_val_std": round(float(v_ch.std()), 3),
        "colorfulness_index": round(float(colorfulness), 3),
    }

    # 2. Shape features (needs Otsu segmentation first to find object contours)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(otsu > 0) > 0.72:
        otsu = cv2.bitwise_not(otsu)

    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = []
    for c in contours:
        if cv2.contourArea(c) >= 25.0:
            valid_contours.append(c)

    overlay = work.copy() if return_overlay else None

    if len(valid_contours) > 0:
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
        area = 0.0
        perimeter = 0.0
        aspect_ratio = 0.0
        circularity = 0.0
        extent = 0.0
        solidity = 0.0
        area_pct = 0.0
        bx, by, bw, bh = 0, 0, 0, 0

    shape_features = {
        "contour_count": len(valid_contours),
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

    # 3. Texture features (GLCM using 32 gray levels across 4 angles)
    quantized = (gray // 8).astype(np.uint8)
    angles = [0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    glcm = graycomatrix(quantized, distances=[1, 3], angles=angles, levels=32, symmetric=True, normed=True)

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

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    flat = {}
    flat.update(color_features)
    flat.update(shape_features)
    flat.update(texture_features)

    bin_labels = []
    for i in range(bins):
        bin_labels.append(f"{i * 16}-{(i + 1) * 16 - 1}")

    bundle = {
        "processing_time_ms": round(elapsed_ms, 3),
        "analysis_dimensions": f"{ww}x{wh}",
        "color": color_features,
        "shape": shape_features,
        "texture": texture_features,
        "color_histogram_16bin": {
            "bins": bin_labels,
            "red": hist_r,
            "green": hist_g,
            "blue": hist_b,
        },
        "flat": flat,
    }
    return bundle, overlay


def feature_vector_from_flat(flat, keys=None):
    default_keys = [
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
    ordered_keys = keys if keys is not None else default_keys
    values = []
    for k in ordered_keys:
        values.append(float(flat.get(k, 0.0)))
    return np.array(values, dtype=np.float64)
