# Image quality and performance metrics (MSE, PSNR, SSIM, sharpness, edge strength)

import math
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric

METRIC_GUIDANCE = {
    "enhancement": "MSE, PSNR, and SSIM show how much pixels changed from the original. Contrast or brightness changes lower PSNR/SSIM even when the image looks clearer.",
    "restoration_smoothing": "MSE, PSNR, SSIM, and sharpness measure how well noise is removed without over-blurring.",
    "sharpening": "Sharpness (Laplacian variance) and edge strength should go up compared to the original image.",
    "compression": "Compression ratio, file size, MSE, PSNR, and SSIM show the tradeoff between smaller file size and image quality.",
    "reconstruction": "MSE, PSNR, and SSIM check how close the reconstructed image is to the original grayscale brightness.",
    "grayscale": "Output is grayscale, so PSNR and SSIM are measured against the original grayscale brightness.",
    "resize": "Image dimensions changed, so pixel-by-pixel MSE, PSNR, and SSIM are marked N/A.",
    "edge_or_mask": "Edge maps and binary masks show outlines/regions, not full photos, so pixel PSNR and SSIM are marked N/A.",
    "transform_non_spatial": "Output shows a frequency spectrum or wavelet sub-bands rather than a spatial photo, so MSE/PSNR/SSIM are marked N/A.",
    "identical": "Input and output images have the same dimensions.",
}


def compute_sharpness_and_edge_strength(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Variance of Laplacian measures how sharp the image is
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Sobel gradient magnitude measures average edge strength
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    return {
        "sharpness_laplacian_var": round(lap_var, 3),
        "edge_strength_sobel": round(edge_strength, 3),
    }


def compute_evaluation_metrics(
    original_bgr,
    processed_bgr,
    processing_time_ms,
    applicability="enhancement",
    original_size_kb=None,
    compressed_size_kb=None,
    compression_ratio=None,
):
    oh, ow = original_bgr.shape[:2]
    oc = original_bgr.shape[2] if original_bgr.ndim == 3 else 1
    ph, pw = processed_bgr.shape[:2]
    pc = processed_bgr.shape[2] if processed_bgr.ndim == 3 else 1

    mse_val = None
    psnr_val = None
    ssim_val = None

    same_shape = (oh == ph) and (ow == pw)
    valid_pixel_modes = {
        "enhancement",
        "restoration_smoothing",
        "sharpening",
        "compression",
        "reconstruction",
        "grayscale",
        "identical",
    }

    if same_shape and applicability in valid_pixel_modes:
        is_gray_out = np.array_equal(processed_bgr[:, :, 0], processed_bgr[:, :, 1])
        if applicability in {"grayscale", "reconstruction"} or (applicability == "compression" and is_gray_out):
            ref = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
            test = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)
            channel_axis = None
        else:
            ref = original_bgr
            test = processed_bgr
            channel_axis = 2

        # Mean Squared Error
        diff = ref.astype(np.float64) - test.astype(np.float64)
        mse = float(np.mean(diff ** 2))
        mse_val = round(mse, 4)

        # Peak Signal-to-Noise Ratio
        if mse <= 1e-12:
            psnr_val = "Infinity (Exact)"
        else:
            psnr_val = round(10.0 * math.log10((255.0 ** 2) / mse), 3)

        # Structural Similarity Index
        min_side = min(ref.shape[0], ref.shape[1])
        if min_side >= 7:
            win_size = 7 if min_side >= 7 else min_side
            ssim_score = ssim_metric(ref, test, data_range=255, channel_axis=channel_axis, win_size=win_size)
            ssim_val = round(float(ssim_score), 4)

    orig_quality = compute_sharpness_and_edge_strength(original_bgr)
    proc_quality = compute_sharpness_and_edge_strength(processed_bgr)

    if original_size_kb is None:
        _, png_orig = cv2.imencode(".png", original_bgr)
        original_size_kb = round(len(png_orig) / 1024.0, 2)
    if compressed_size_kb is None:
        _, png_proc = cv2.imencode(".png", processed_bgr)
        compressed_size_kb = round(len(png_proc) / 1024.0, 2)

    return {
        "mse": mse_val,
        "psnr_db": psnr_val,
        "ssim": ssim_val,
        "original_sharpness": orig_quality["sharpness_laplacian_var"],
        "processed_sharpness": proc_quality["sharpness_laplacian_var"],
        "original_edge_strength": orig_quality["edge_strength_sobel"],
        "processed_edge_strength": proc_quality["edge_strength_sobel"],
        "processing_time_ms": round(float(processing_time_ms), 3),
        "original_dimensions": f"{ow}x{oh}x{oc}",
        "processed_dimensions": f"{pw}x{ph}x{pc}",
        "original_size_kb": original_size_kb,
        "processed_size_kb": compressed_size_kb,
        "compression_ratio": compression_ratio,
        "metric_applicability": applicability,
        "suitability_explanation": METRIC_GUIDANCE.get(applicability, "Metrics shown where applicable."),
    }
