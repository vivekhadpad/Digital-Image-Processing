# Dataset explorer helpers: check formats, dimensions, corrupted files, and duplicates

from collections import Counter
import hashlib
import json
import os
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from utils.image_utils import MODELS_DIR, SAMPLES_DIR, get_dataset_source_dir


def load_verified_audit():
    audit_path = os.path.join(MODELS_DIR, "dataset_audit.json")
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {}


def inspect_directory_live(target_dir=None, max_files=120):
    folder = target_dir if target_dir else get_dataset_source_dir()
    if not os.path.isdir(folder):
        return {"total_scanned": 0, "records": [], "invalid_files": [], "duplicates": []}

    all_files = []
    for fname in sorted(os.listdir(folder)):
        full_path = os.path.join(folder, fname)
        if not fname.startswith(".") and os.path.isfile(full_path):
            all_files.append(fname)

    # Pick evenly spaced files if the folder is very large
    if len(all_files) > max_files:
        indices = np.linspace(0, len(all_files) - 1, max_files, dtype=int)
        selected = []
        for i in indices:
            selected.append(all_files[i])
    else:
        selected = all_files

    records = []
    invalid_files = []
    seen_hashes = {}
    duplicates = []
    format_counts = Counter()
    channel_counts = Counter()

    for fname in selected:
        fpath = os.path.join(folder, fname)
        size_kb = round(os.path.getsize(fpath) / 1024.0, 2)

        # Compute file hash to spot exact duplicates
        with open(fpath, "rb") as fp:
            file_hash = hashlib.sha256(fp.read()).hexdigest()

        if file_hash in seen_hashes:
            duplicates.append({"file": fname, "duplicate_of": seen_hashes[file_hash]})
        else:
            seen_hashes[file_hash] = fname

        # Open and verify the image content
        try:
            with Image.open(fpath) as probe:
                probe.verify()
            with Image.open(fpath) as im:
                im.load()
                w, h = im.size
                fmt = im.format or "UNKNOWN"
                mode = im.mode
                ch = len(im.getbands())
                format_counts[fmt] += 1
                channel_counts[f"{mode} ({ch}ch)"] += 1
                aspect = round(w / float(h), 3) if h > 0 else 0.0
                records.append({
                    "filename": fname,
                    "format": fmt,
                    "mode": mode,
                    "width": w,
                    "height": h,
                    "channels": ch,
                    "size_kb": size_kb,
                    "aspect_ratio": aspect,
                })
        except (UnidentifiedImageError, OSError, SyntaxError) as err:
            invalid_files.append({"filename": fname, "error": str(err)})

    df = pd.DataFrame(records)
    return {
        "source_folder": os.path.basename(folder),
        "total_files_in_folder": len(all_files),
        "total_scanned": len(selected),
        "valid_count": len(records),
        "invalid_files": invalid_files,
        "duplicates": duplicates,
        "format_distribution": dict(format_counts),
        "channel_distribution": dict(channel_counts),
        "dataframe": df,
    }


def list_explorer_samples():
    folder = SAMPLES_DIR
    if not os.path.isdir(SAMPLES_DIR) or not os.listdir(SAMPLES_DIR):
        folder = get_dataset_source_dir()

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    samples = []
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith(valid_exts):
            fpath = os.path.join(folder, fname)
            size_kb = round(os.path.getsize(fpath) / 1024.0, 2)
            samples.append({"filename": fname, "path": fpath, "size_kb": size_kb})
        if len(samples) >= 48:
            break
    return samples
