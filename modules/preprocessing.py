# Basic preprocessing helpers (color conversion, resizing, histogram arrays)

import time
import cv2
import numpy as np

INTERPOLATION_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
    "area": cv2.INTER_AREA,
}


def compute_histogram_data(bgr):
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


def to_grayscale(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "operation": "rgb_to_grayscale",
        "title": "RGB to Grayscale Conversion",
        "purpose": "Converts color into a single brightness channel.",
        "processing_time_ms": round(elapsed_ms, 3),
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
        "histogram": compute_histogram_data(out),
        "metric_applicability": "grayscale",
    }


def to_hsv(bgr):
    start = time.perf_counter()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    h_vis = cv2.applyColorMap((h_ch.astype(np.float32) * (255.0 / 179.0)).astype(np.uint8), cv2.COLORMAP_HSV)
    s_vis = cv2.cvtColor(s_ch, cv2.COLOR_GRAY2BGR)
    v_vis = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2BGR)

    target_h, target_w = bgr.shape[:2]
    panel_w = max(1, target_w // 3)
    h_panel = cv2.resize(h_vis, (panel_w, target_h), interpolation=cv2.INTER_AREA)
    s_panel = cv2.resize(s_vis, (panel_w, target_h), interpolation=cv2.INTER_AREA)
    v_panel = cv2.resize(v_vis, (target_w - 2 * panel_w, target_h), interpolation=cv2.INTER_AREA)
    composite = np.hstack([h_panel, s_panel, v_panel])

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return composite, {
        "operation": "rgb_to_hsv",
        "title": "RGB to HSV Decomposition",
        "purpose": "Splits image into Hue, Saturation, and Value channels.",
        "processing_time_ms": round(elapsed_ms, 3),
        "hue_mean_deg": round(float(h_ch.mean()) * 2.0, 2),
        "saturation_mean": round(float(s_ch.mean()), 2),
        "value_mean": round(float(v_ch.mean()), 2),
        "histogram": compute_histogram_data(hsv),
        "metric_applicability": "transform_non_spatial",
    }


def resize_image(bgr, width, height, interpolation="bilinear", keep_aspect=True):
    start = time.perf_counter()
    orig_h, orig_w = bgr.shape[:2]
    width = max(16, min(4096, int(width)))
    height = max(16, min(4096, int(height)))

    if keep_aspect:
        scale = min(width / float(orig_w), height / float(orig_h))
        width = max(16, int(round(orig_w * scale)))
        height = max(16, int(round(orig_h * scale)))

    flag = INTERPOLATION_MAP.get(interpolation.lower(), cv2.INTER_LINEAR)
    resized = cv2.resize(bgr, (width, height), interpolation=flag)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return resized, {
        "operation": "resize",
        "title": f"Image Resizing ({interpolation.title()})",
        "purpose": "Resizes image resolution using the chosen interpolation method.",
        "processing_time_ms": round(elapsed_ms, 3),
        "original_dimensions": f"{orig_w}x{orig_h}",
        "new_dimensions": f"{width}x{height}",
        "histogram": compute_histogram_data(resized),
        "metric_applicability": "resize",
    }
