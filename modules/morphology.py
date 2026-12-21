# Morphological image operations (erosion, dilation, opening, closing)

import time
import cv2
import numpy as np


def _build_structuring_element(shape, ksize):
    k = max(3, min(21, int(ksize)))
    if k % 2 == 0:
        k += 1

    s = shape.lower()
    if s == "ellipse":
        morph_type = cv2.MORPH_ELLIPSE
    elif s == "cross":
        morph_type = cv2.MORPH_CROSS
    else:
        morph_type = cv2.MORPH_RECT
    return cv2.getStructuringElement(morph_type, (k, k))


def _prepare_morph_input(bgr, domain="binary"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if domain.lower() == "grayscale":
        return gray
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def apply_morphology(bgr, operation="erosion", shape="rectangle", ksize=5, iterations=1, domain="binary"):
    start = time.perf_counter()
    se = _build_structuring_element(shape, ksize)
    iters = max(1, min(6, int(iterations)))
    src = _prepare_morph_input(bgr, domain=domain)

    op = operation.lower()
    if op == "erosion":
        res = cv2.erode(src, se, iterations=iters)
        purpose = "Shrinks white foreground objects and removes tiny white noise dots."
    elif op == "dilation":
        res = cv2.dilate(src, se, iterations=iters)
        purpose = "Expands white foreground objects to bridge small gaps and fill pinholes."
    elif op == "opening":
        res = cv2.morphologyEx(src, cv2.MORPH_OPEN, se, iterations=iters)
        purpose = "Erosion followed by dilation; removes small white specks without shrinking main objects."
    elif op == "closing":
        res = cv2.morphologyEx(src, cv2.MORPH_CLOSE, se, iterations=iters)
        purpose = "Dilation followed by erosion; fills small dark holes inside objects."
    else:
        raise ValueError(f"Unsupported morphological operation: {operation}")

    out = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Morphological {op.title()} ({shape.title()} {se.shape[0]}x{se.shape[1]}, iter={iters})",
        "purpose": purpose,
        "foreground_pct": round(float(np.mean(res > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
