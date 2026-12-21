# Image acquisition and file validation wrapper

import os
import re
import time
import uuid
import cv2
from utils.validators import ALLOWED_EXTENSIONS, ImageValidationError, validate_and_decode_image


def is_allowed_extension(filename):
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _clean_filename(name):
    base = os.path.basename(name or "image.png")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "image.png"


def validate_and_decode_bytes(raw_bytes, original_filename, max_bytes=16 * 1024 * 1024, min_dim=16, max_dim=8192):
    bgr, meta = validate_and_decode_image(
        raw_bytes,
        _clean_filename(original_filename),
        max_bytes=max_bytes,
        min_dim=min_dim,
        max_dim=max_dim,
    )
    meta["original_filename"] = meta.pop("filename")
    return bgr, meta


def save_temp_upload(bgr, raw_bytes, metadata, upload_dir, max_process_dim=1600):
    os.makedirs(upload_dir, exist_ok=True)
    image_id = uuid.uuid4().hex[:12]
    ext = os.path.splitext(metadata["original_filename"])[1].lower() or ".png"

    raw_name = f"{image_id}_raw{ext}"
    work_name = f"{image_id}_work.png"

    with open(os.path.join(upload_dir, raw_name), "wb") as fp:
        fp.write(raw_bytes)

    h, w = bgr.shape[:2]
    work_bgr = bgr
    scaled = False
    if max(h, w) > max_process_dim:
        scale = max_process_dim / float(max(h, w))
        work_bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        scaled = True

    cv2.imwrite(os.path.join(upload_dir, work_name), work_bgr)

    record = {
        "image_id": image_id,
        "raw_filename": raw_name,
        "work_filename": work_name,
        "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "working_width": int(work_bgr.shape[1]),
        "working_height": int(work_bgr.shape[0]),
        "scaled_for_web": scaled,
    }
    record.update(metadata)
    return record


def load_image_bgr(path, max_dim=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError("Unable to read image from disk.")
    if max_dim is not None and max(img.shape[:2]) > max_dim:
        h, w = img.shape[:2]
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return img
