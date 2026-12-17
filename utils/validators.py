"""Image validation and integrity helpers (supports JPG, JPEG, PNG, BMP, TIFF)."""

from __future__ import annotations

import os
from io import BytesIO
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}


class ImageValidationError(ValueError):
    """Raised when an uploaded or dataset image fails content or constraint checks."""


def validate_and_decode_image(
    raw_bytes: bytes,
    filename: str,
    max_bytes: int = 25 * 1024 * 1024,
    min_dim: int = 16,
    max_dim: int = 8192,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validate file extension, true binary header/stream integrity via Pillow.verify(),
    size limits, and spatial dimensions, returning a BGR uint8 OpenCV ndarray and metadata.
    """
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"File size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds {max_bytes / (1024 * 1024):.1f} MB limit."
        )

    safe_name = os.path.basename(filename or "image.png")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported extension '{ext or 'none'}'. Supported: JPG, JPEG, PNG, BMP, TIFF."
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(f"Corrupted or non-image binary content: {exc}") from exc

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            f"Detected image format '{detected_format or 'unknown'}' is not supported."
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            original_mode = img.mode
            width, height = img.size
            if width < min_dim or height < min_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are smaller than minimum {min_dim}x{min_dim}."
                )
            if width > max_dim or height > max_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed maximum {max_dim}x{max_dim}."
                )

            if img.mode == "L":
                arr = np.asarray(img, dtype=np.uint8)
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                channels = 1
            elif img.mode in ("RGBA", "LA", "P"):
                rgb = img.convert("RGB")
                bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                channels = len(img.getbands())
            else:
                rgb = img.convert("RGB")
                bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                channels = len(img.getbands())
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image pixels: {exc}") from exc

    metadata = {
        "filename": safe_name,
        "format": detected_format,
        "mode": original_mode,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "file_size_bytes": int(len(raw_bytes)),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "file_size_mb": round(len(raw_bytes) / (1024.0 * 1024.0), 3),
        "aspect_ratio": round(width / float(height), 4) if height else 0.0,
        "megapixels": round((width * height) / 1_000_000.0, 3),
    }
    return bgr, metadata
