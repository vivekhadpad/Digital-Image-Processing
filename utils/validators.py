# Image upload validation (JPG, JPEG, PNG, BMP, TIFF)

import os
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}


class ImageValidationError(ValueError):
    pass


def validate_and_decode_image(raw_bytes, filename, max_bytes=25 * 1024 * 1024, min_dim=16, max_dim=8192):
    # Check that file is not empty or too large
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(f"File size ({size_mb:.2f} MB) exceeds {limit_mb:.1f} MB limit.")

    # Check the file extension
    safe_name = os.path.basename(filename or "image.png")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(f"Unsupported extension '{ext}'. Use JPG, JPEG, PNG, BMP, or TIFF.")

    # Check real image header using Pillow (not just file name)
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as err:
        raise ImageValidationError(f"Invalid or corrupted image file: {err}")

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(f"Unsupported image format: {detected_format}")

    # Load full image and check width/height limits
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            original_mode = img.mode
            width, height = img.size

            if width < min_dim or height < min_dim:
                raise ImageValidationError(f"Image ({width}x{height}) is smaller than {min_dim}x{min_dim}.")
            if width > max_dim or height > max_dim:
                raise ImageValidationError(f"Image ({width}x{height}) is larger than {max_dim}x{max_dim}.")

            if img.mode == "L":
                gray_arr = np.asarray(img, dtype=np.uint8)
                bgr = cv2.cvtColor(gray_arr, cv2.COLOR_GRAY2BGR)
                channels = 1
            else:
                rgb_img = img.convert("RGB")
                rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
                channels = len(img.getbands())
    except ImageValidationError:
        raise
    except Exception as err:
        raise ImageValidationError(f"Could not read image pixels: {err}")

    # Save basic image details in a dictionary
    aspect = round(width / float(height), 4) if height > 0 else 0.0
    metadata = {
        "filename": safe_name,
        "format": detected_format,
        "mode": original_mode,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "file_size_bytes": len(raw_bytes),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "file_size_mb": round(len(raw_bytes) / (1024.0 * 1024.0), 3),
        "aspect_ratio": aspect,
        "megapixels": round((width * height) / 1_000_000.0, 3),
    }
    return bgr, metadata
