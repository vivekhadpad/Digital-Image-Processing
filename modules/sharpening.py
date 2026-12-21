# Image sharpening algorithms

import time
import cv2
import numpy as np


def laplacian_sharpening(bgr, strength=0.6, ksize=3):
    start = time.perf_counter()
    k = 3 if int(ksize) <= 3 else 5
    strength = max(0.1, min(2.5, float(strength)))

    # Compute 2nd derivative and subtract it from the original image
    lap = cv2.Laplacian(bgr.astype(np.float32), cv2.CV_32F, ksize=k)
    sharpened = bgr.astype(np.float32) - strength * lap
    out = np.clip(sharpened, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Laplacian Sharpening (strength={strength:.2f}, k={k})",
        "purpose": "Highlights fine details using the second derivative of pixel intensity.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def unsharp_masking(bgr, sigma=1.5, amount=1.2):
    start = time.perf_counter()
    sigma = max(0.4, min(5.0, float(sigma)))
    amount = max(0.2, min(3.0, float(amount)))

    # Subtract blurred image from original and add details back
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Unsharp Masking (sigma={sigma:.1f}, amount={amount:.2f})",
        "purpose": "Extracts edge detail by subtracting a blurred copy and adding it back to sharpen.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def high_boost_filtering(bgr, boost_k=1.8, sigma=1.5):
    start = time.perf_counter()
    k = max(1.0, min(4.0, float(boost_k)))
    sigma = max(0.4, min(5.0, float(sigma)))

    lowpass = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), sigmaX=sigma)
    highpass = bgr.astype(np.float32) - lowpass
    out = np.clip(bgr.astype(np.float32) + k * highpass, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"High-Boost Filtering (k={k:.2f}, sigma={sigma:.1f})",
        "purpose": "Boosts high-frequency edges using factor k >= 1 while keeping overall brightness.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }


def sobel_sharpening(bgr, weight=0.45):
    start = time.perf_counter()
    weight = max(0.1, min(1.5, float(weight)))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    grad_3ch = cv2.cvtColor(grad_norm, cv2.COLOR_GRAY2BGR).astype(np.float32)

    out = np.clip(bgr.astype(np.float32) + weight * grad_3ch, 0, 255).astype(np.uint8)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out, {
        "algorithm": f"Sobel Gradient Sharpening (weight={weight:.2f})",
        "purpose": "Adds scaled Sobel edge strength back onto the image to emphasize outlines.",
        "processing_time_ms": round(elapsed_ms, 3),
        "applicability": "sharpening",
    }
