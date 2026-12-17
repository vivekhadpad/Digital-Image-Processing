"""Module 1: Image Acquisition, Security Validation, and Metadata Extraction."""

from __future__ import annotations

import os
import re
import time
import uuid
from io import BytesIO
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "image.png")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "image.png"


class ImageValidationError(ValueError):
    """Raised when an uploaded or selected image fails content or constraint checks."""


def is_allowed_extension(filename: str) -> bool:
    """Return True if the filename has a supported image extension."""
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_and_decode_bytes(
    raw_bytes: bytes,
    original_filename: str,
    max_bytes: int = 16 * 1024 * 1024,
    min_dim: int = 16,
    max_dim: int = 8192,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validate image content (not just filename extension) and decode to BGR uint8 ndarray.

    Uses Pillow verify() + load() to inspect format headers and detect truncated/corrupt files,
    followed by OpenCV-compatible RGB->BGR normalization.
    """
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"File size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds the {limit_mb:.1f} MB upload limit."
        )

    safe_name = _safe_filename(original_filename or "image.png")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed: JPG, JPEG, PNG, BMP, TIFF."
        )

    # Verify true image header & stream integrity using Pillow
    try:
        with Image.open(BytesIO(raw_bytes)) as img_probe:
            detected_format = (img_probe.format or "").upper()
            img_probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image content: {exc}") from exc

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            f"Image content format '{detected_format or 'unknown'}' does not match allowed formats (JPEG, PNG, BMP)."
        )

    # Full decode
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            original_mode = img.mode
            width, height = img.size
            if width < min_dim or height < min_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are below minimum {min_dim}x{min_dim}."
                )
            if width > max_dim or height > max_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed maximum {max_dim}x{max_dim}."
                )

            if img.mode == "L":
                arr = np.asarray(img, dtype=np.uint8)
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                channels = 1
            elif img.mode == "RGBA":
                # Composite alpha over dark-neutral background or drop alpha cleanly
                rgb = img.convert("RGB")
                bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                channels = 4
            else:
                rgb = img.convert("RGB")
                bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                channels = len(img.getbands())
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image pixels: {exc}") from exc

    metadata = {
        "original_filename": safe_name,
        "format": detected_format,
        "mode": original_mode,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "file_size_bytes": int(len(raw_bytes)),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "file_size_mb": round(len(raw_bytes) / (1024.0 * 1024.0), 3),
        "aspect_ratio": round(width / height, 4) if height else 0.0,
        "megapixels": round((width * height) / 1_000_000.0, 3),
    }
    return bgr, metadata


def save_temp_upload(
    bgr: np.ndarray,
    raw_bytes: bytes,
    metadata: Dict[str, Any],
    upload_dir: str,
    max_process_dim: int = 1600,
) -> Dict[str, Any]:
    """
    Persist a validated image safely under upload_dir using a UUID filename.

    Also prepares a normalized working PNG (bounded by max_process_dim if oversized)
    for responsive web processing while recording exact original dimensions.
    """
    os.makedirs(upload_dir, exist_ok=True)
    image_id = uuid.uuid4().hex[:12]
    ext = os.path.splitext(metadata["original_filename"])[1].lower() or ".png"
    stored_raw_name = f"{image_id}_raw{ext}"
    stored_work_name = f"{image_id}_work.png"

    raw_path = os.path.join(upload_dir, stored_raw_name)
    work_path = os.path.join(upload_dir, stored_work_name)

    with open(raw_path, "wb") as fp:
        fp.write(raw_bytes)

    h, w = bgr.shape[:2]
    work_bgr = bgr
    scaled_for_preview = False
    if max(h, w) > max_process_dim:
        scale = max_process_dim / float(max(h, w))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        work_bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        scaled_for_preview = True

    cv2.imwrite(work_path, work_bgr)

    record = {
        "image_id": image_id,
        "raw_filename": stored_raw_name,
        "work_filename": stored_work_name,
        "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "working_width": int(work_bgr.shape[1]),
        "working_height": int(work_bgr.shape[0]),
        "scaled_for_web": scaled_for_preview,
        **metadata,
    }
    return record


def load_image_bgr(path: str, max_dim: Optional[int] = None) -> np.ndarray:
    """Safely load an image from disk as BGR uint8, optionally downscaling max dimension."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError("Unable to read stored image from disk.")
    if max_dim is not None and max(img.shape[:2]) > max_dim:
        h, w = img.shape[:2]
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return img
