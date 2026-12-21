# Frequency domain analysis (DFT, FFT, low-pass/high-pass filtering, reconstruction)

import time
import cv2
import numpy as np


def _spectrum_to_bgr(fshift):
    magnitude = np.abs(fshift)
    log_mag = 20.0 * np.log1p(magnitude)
    norm = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def _frequency_mask(shape, cutoff, mode="lowpass", filter_type="gaussian", order=2):
    rows, cols = shape
    crow = rows // 2
    ccol = cols // 2
    y = np.arange(rows)[:, None] - crow
    x = np.arange(cols)[None, :] - ccol
    dist = np.sqrt(x * x + y * y)
    d0 = max(2.0, float(cutoff))

    ftype = filter_type.lower()
    if ftype == "ideal":
        mask = (dist <= d0).astype(np.float32)
    elif ftype == "butterworth":
        n = max(1, min(6, int(order)))
        with np.errstate(divide="ignore", invalid="ignore"):
            mask = 1.0 / (1.0 + np.power(dist / d0, 2 * n))
        mask = np.nan_to_num(mask, nan=1.0).astype(np.float32)
    else:
        mask = np.exp(-(dist ** 2) / (2.0 * (d0 ** 2))).astype(np.float32)

    if mode.lower() == "highpass":
        mask = 1.0 - mask
    return mask


def compute_dft_and_fft(bgr, method="fft"):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    if method.lower() == "dft":
        dft = cv2.dft(gray, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft, axes=(0, 1))
        magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
        log_mag = 20.0 * np.log1p(magnitude)
        norm = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        spectrum_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        title = "2D Discrete Fourier Transform (cv2.dft)"
        purpose = "Breaks the image into sine/cosine frequency components; bright center is average brightness and outer parts are sharp edges."
    else:
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        spectrum_bgr = _spectrum_to_bgr(fshift)
        magnitude = np.abs(fshift)
        title = "2D Fast Fourier Transform (FFT Magnitude Spectrum)"
        purpose = "Computes the 2D frequency spectrum quickly via FFT; center holds smooth regions and outer pixels hold edges and noise."

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    dc_val = float(magnitude[cy, cx])
    total_energy = float(np.sum(magnitude ** 2))

    r_low = max(4, int(min(h, w) * 0.1))
    y, x = np.ogrid[:h, :w]
    low_mask = ((x - cx) ** 2 + (y - cy) ** 2) <= (r_low ** 2)
    low_energy_pct = (float(np.sum(magnitude[low_mask] ** 2)) / max(1e-9, total_energy)) * 100.0

    return spectrum_bgr, {
        "operation": method.lower(),
        "title": title,
        "purpose": purpose,
        "processing_time_ms": round(elapsed_ms, 3),
        "dc_component_magnitude": round(dc_val, 2),
        "low_freq_energy_pct": round(low_energy_pct, 2),
        "high_freq_energy_pct": round(100.0 - low_energy_pct, 2),
        "metric_applicability": "transform_non_spatial",
    }


def frequency_filter_and_reconstruct(bgr, mode="lowpass", filter_type="gaussian", cutoff_ratio=0.18, order=2):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows, cols = gray.shape
    cutoff_ratio = max(0.02, min(0.85, float(cutoff_ratio)))
    cutoff_px = cutoff_ratio * (min(rows, cols) / 2.0)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mask = _frequency_mask((rows, cols), cutoff=cutoff_px, mode=mode, filter_type=filter_type, order=order)
    filtered_shift = fshift * mask

    spectrum_bgr = _spectrum_to_bgr(filtered_shift)
    f_ishift = np.fft.ifftshift(filtered_shift)
    reconstructed = np.real(np.fft.ifft2(f_ishift))

    if mode.lower() == "highpass":
        recon_vis = np.clip(np.abs(reconstructed), 0, 255).astype(np.uint8)
        title = f"{filter_type.title()} High-Pass Filter & Reconstruction"
        purpose = "Removes smooth low frequencies to keep sharp edges and rebuilds the image with Inverse FFT."
        applicability = "edge_or_mask"
    else:
        recon_vis = np.clip(reconstructed, 0, 255).astype(np.uint8)
        title = f"{filter_type.title()} Low-Pass Filter & Reconstruction"
        purpose = "Keeps smooth low frequencies inside the cutoff radius and blurs fine detail via Inverse FFT."
        applicability = "reconstruction"

    out_bgr = cv2.cvtColor(recon_vis, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    total_energy = float(np.sum(np.abs(fshift) ** 2))
    retained_energy = float(np.sum(np.abs(filtered_shift) ** 2))
    retained_pct = (retained_energy / max(1e-9, total_energy)) * 100.0

    return out_bgr, spectrum_bgr, {
        "operation": f"frequency_{mode.lower()}",
        "title": title,
        "purpose": purpose,
        "processing_time_ms": round(elapsed_ms, 3),
        "filter_type": filter_type.lower(),
        "cutoff_ratio": round(cutoff_ratio, 3),
        "cutoff_radius_px": round(cutoff_px, 1),
        "retained_spectral_energy_pct": round(retained_pct, 2),
        "metric_applicability": applicability,
    }


def fft_reconstruction_demo(bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    spectrum_bgr = _spectrum_to_bgr(fshift)
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(fshift)))
    recon_u8 = np.clip(np.round(recon), 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2BGR)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out_bgr, spectrum_bgr, {
        "operation": "fft_reconstruction",
        "title": "Frequency-Domain Inverse FFT Reconstruction",
        "purpose": "Runs FFT and Inverse FFT without filtering to confirm lossless reconstruction.",
        "processing_time_ms": round(elapsed_ms, 3),
        "retained_spectral_energy_pct": 100.0,
        "metric_applicability": "reconstruction",
    }
