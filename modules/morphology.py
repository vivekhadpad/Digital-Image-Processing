"""Module 11 (Backend): Morphological Operations (Erosion, Dilation, Opening, Closing)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def _build_structuring_element(shape: str, ksize: int) -> np.ndarray:
    k = max(3, min(21, int(ksize)))
    if k % 2 == 0:
        k += 1
    shape_map = {
        "rectangle": cv2.MORPH_RECT,
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    morph_type = shape_map.get(shape.lower(), cv2.MORPH_RECT)
    return cv2.getStructuringElement(morph_type, (k, k))


def _prepare_morph_input(bgr: np.ndarray, domain: str = "binary") -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if domain.lower() == "grayscale":
        return gray
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def apply_morphology(
    bgr: np.ndarray,
    operation: str = "erosion",
    shape: str = "rectangle",
    ksize: int = 5,
    iterations: int = 1,
    domain: str = "binary",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Execute Erosion, Dilation, Opening, or Closing with Rectangular, Elliptical, or Cross kernel.
    """
    t0 = time.perf_counter()
    se = _build_structuring_element(shape, ksize)
    iters = max(1, min(6, int(iterations)))
    src = _prepare_morph_input(bgr, domain=domain)

    op = operation.lower()
    if op == "erosion":
        res = cv2.erode(src, se, iterations=iters)
        purpose = "Shrinks foreground boundaries and removes small isolated white noise specks smaller than the structuring element."
    elif op == "dilation":
        res = cv2.dilate(src, se, iterations=iters)
        purpose = "Expands foreground objects, bridging narrow gaps and filling tiny interior pinholes."
    elif op == "opening":
        res = cv2.morphologyEx(src, cv2.MORPH_OPEN, se, iterations=iters)
        purpose = "Erosion followed by dilation; eliminates foreground salt noise while preserving the original area of larger objects."
    elif op == "closing":
        res = cv2.morphologyEx(src, cv2.MORPH_CLOSE, se, iterations=iters)
        purpose = "Dilation followed by erosion; closes small dark holes inside objects and joins broken contour segments."
    else:
        raise ValueError(f"Unsupported morphological operation '{operation}'.")

    out = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "algorithm": f"Morphological {op.title()} ({shape.title()} {se.shape[0]}x{se.shape[1]}, iter={iters})",
        "purpose": purpose,
        "foreground_pct": round(float(np.mean(res > 0) * 100.0), 2),
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "edge_or_mask",
    }
