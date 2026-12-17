"""Module 2 (Backend): Dataset Explorer, Integrity Inspection, and Duplicate Detection."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from utils.image_utils import MODELS_DIR, SAMPLES_DIR, get_dataset_source_dir


def load_verified_audit() -> Dict[str, Any]:
    """Load the precomputed 800-image Dataset/ audit JSON if present."""
    audit_path = os.path.join(MODELS_DIR, "dataset_audit.json")
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {}


def inspect_directory_live(target_dir: Optional[str] = None, max_files: int = 120) -> Dict[str, Any]:
    """
    Scan an image directory live to inspect formats, dimensions, channels,
    file sizes, invalid/corrupted files, and SHA-256 duplicates.
    """
    folder = target_dir or get_dataset_source_dir()
    if not os.path.isdir(folder):
        return {"total_scanned": 0, "records": [], "invalid_files": [], "duplicates": []}

    all_files = sorted(
        f for f in os.listdir(folder)
        if not f.startswith(".") and os.path.isfile(os.path.join(folder, f))
    )

    if len(all_files) > max_files:
        idx = np.linspace(0, len(all_files) - 1, max_files, dtype=int)
        selected = [all_files[i] for i in idx]
    else:
        selected = all_files

    records: List[Dict[str, Any]] = []
    invalid_files: List[Dict[str, str]] = []
    seen_hashes: Dict[str, str] = {}
    duplicates: List[Dict[str, str]] = []

    format_counts = Counter()
    channel_counts = Counter()

    for fname in selected:
        fpath = os.path.join(folder, fname)
        size_kb = round(os.path.getsize(fpath) / 1024.0, 2)

        with open(fpath, "rb") as fp:
            sha = hashlib.sha256(fp.read()).hexdigest()
        if sha in seen_hashes:
            duplicates.append({"file": fname, "duplicate_of": seen_hashes[sha]})
        else:
            seen_hashes[sha] = fname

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
                records.append({
                    "filename": fname,
                    "format": fmt,
                    "mode": mode,
                    "width": w,
                    "height": h,
                    "channels": ch,
                    "size_kb": size_kb,
                    "aspect_ratio": round(w / float(h), 3) if h else 0.0,
                })
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            invalid_files.append({"filename": fname, "error": str(exc)})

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


def list_explorer_samples() -> List[Dict[str, Any]]:
    """Return image entries from samples/ (or Dataset/ fallback) for gallery preview."""
    folder = SAMPLES_DIR if os.path.isdir(SAMPLES_DIR) and os.listdir(SAMPLES_DIR) else get_dataset_source_dir()
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    )[:48]
    return [
        {
            "filename": f,
            "path": os.path.join(folder, f),
            "size_kb": round(os.path.getsize(os.path.join(folder, f)) / 1024.0, 2),
        }
        for f in files
    ]
