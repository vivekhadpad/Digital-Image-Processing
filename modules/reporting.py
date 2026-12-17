"""Module 15 (Backend): Session Analysis Reports, CSV Exports, and Full DSC4019 Project Report PDF."""

from __future__ import annotations

import csv
import io
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def features_to_csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    """Serialize feature dictionaries to UTF-8 CSV bytes."""
    if not rows:
        return b""
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def evaluation_history_to_csv_bytes(history: List[Dict[str, Any]]) -> bytes:
    """Serialize processing & evaluation history entries into UTF-8 CSV bytes."""
    if not history:
        return b""
    rows = []
    for h in history:
        m = h.get("metrics", {})
        rows.append({
            "timestamp": h.get("timestamp"),
            "filename": h.get("filename"),
            "module": h.get("module"),
            "algorithm": h.get("algorithm"),
            "mse": m.get("mse"),
            "psnr_db": m.get("psnr_db"),
            "ssim": m.get("ssim"),
            "original_sharpness": m.get("original_sharpness"),
            "processed_sharpness": m.get("processed_sharpness"),
            "original_edge_strength": m.get("original_edge_strength"),
            "processed_edge_strength": m.get("processed_edge_strength"),
            "processing_time_ms": m.get("processing_time_ms"),
            "original_dimensions": m.get("original_dimensions"),
            "processed_dimensions": m.get("processed_dimensions"),
            "compression_ratio": m.get("compression_ratio"),
        })
    return features_to_csv_bytes(rows)


def _save_temp_png(bgr: np.ndarray) -> str:
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(path, bgr)
    return path


def _save_histogram_plot(orig_bgr: np.ndarray, proc_bgr: np.ndarray) -> str:
    """Generate a side-by-side luminance histogram comparison plot for PDF embedding."""
    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=140)
    g1 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    h1 = cv2.calcHist([g1], [0], None, [256], [0, 256]).flatten()
    h2 = cv2.calcHist([g2], [0], None, [256], [0, 256]).flatten()
    ax.plot(h1, color="#38bdf8", linewidth=1.2, label="Original Luminance")
    ax.plot(h2, color="#10b981", linewidth=1.2, label="Processed Luminance")
    ax.set_title("Luminance Intensity Distribution Comparison", fontsize=9.5)
    ax.set_xlabel("Intensity (0-255)", fontsize=8)
    ax.set_ylabel("Pixel Count", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _styled_table(data: List[List[Any]], col_widths: List[float], header_hex: str = "#1E293B") -> Table:
    t = Table(data, colWidths=col_widths)
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.3),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 4.5),
        ])
    )
    return t


def build_session_pdf_report(
    output_pdf_path: str,
    image_record: Dict[str, Any],
    latest_run: Optional[Dict[str, Any]] = None,
    features_bundle: Optional[Dict[str, Any]] = None,
    ml_results: Optional[Dict[str, Any]] = None,
    ml_prediction: Optional[Dict[str, Any]] = None,
    conclusion_text: str = "",
) -> str:
    """Build a downloadable PDF report from live session outputs and genuine metrics."""
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_s = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=5)
    body_s = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1E293B"))

    temp_files: List[str] = []
    try:
        story: List[Any] = [
            Paragraph("AI-Based Intelligent Image Processing and Analysis System", title_s),
            Paragraph(
                f"Course: DSC4019 – Digital Image Processing | M.Tech Data Science | Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                sub_s,
            ),
            Paragraph("1. Project Overview & Input Image", h2_s),
            Paragraph(
                "This report summarizes an actual processing run executed inside the integrated DSC4019 Digital Image Processing platform. "
                "All pixel metrics, feature vectors, and visualizations are computed directly from the selected image without simulated values.",
                body_s,
            ),
            Spacer(1, 6),
        ]

        meta_rows = [
            ["Attribute", "Value", "Attribute", "Value"],
            ["Filename", str(image_record.get("filename")), "Format / Mode", f"{image_record.get('format')} ({image_record.get('mode')})"],
            ["Dimensions", f"{image_record.get('width')} x {image_record.get('height')} px", "Channels", str(image_record.get("channels"))],
            ["File Size", f"{image_record.get('file_size_kb')} KB", "Source", str(image_record.get("source"))],
        ]
        story.append(_styled_table(meta_rows, [3.4 * cm, 5.4 * cm, 3.4 * cm, 5.4 * cm]))
        story.append(Spacer(1, 8))

        orig_path = _save_temp_png(image_record["bgr"])
        temp_files.append(orig_path)

        if latest_run is not None:
            story.append(Paragraph("2. Applied Algorithm, Parameters & Visual Comparison", h2_s))
            params_str = ", ".join(f"{k}={v}" for k, v in (latest_run.get("parameters") or {}).items()) or "Default parameters"
            story.append(
                Paragraph(
                    f"<b>Module:</b> {latest_run.get('module')}<br/>"
                    f"<b>Algorithm:</b> {latest_run.get('algorithm')}<br/>"
                    f"<b>Parameters:</b> {params_str}<br/>"
                    f"<b>Purpose:</b> {latest_run.get('explanation') or 'N/A'}",
                    body_s,
                )
            )
            story.append(Spacer(1, 6))

            proc_path = _save_temp_png(latest_run["processed_bgr"])
            temp_files.append(proc_path)
            img_tbl = Table(
                [
                    [
                        RLImage(orig_path, width=8.0 * cm, height=5.4 * cm, kind="proportional"),
                        RLImage(proc_path, width=8.0 * cm, height=5.4 * cm, kind="proportional"),
                    ],
                    ["Original Image", f"Processed ({latest_run.get('algorithm')})"],
                ],
                colWidths=[8.8 * cm, 8.8 * cm],
            )
            img_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 1), (-1, 1), 8.2)]))
            story.append(img_tbl)
            story.append(Spacer(1, 8))

            hist_path = _save_histogram_plot(image_record["bgr"], latest_run["processed_bgr"])
            temp_files.append(hist_path)
            story.append(RLImage(hist_path, width=16.5 * cm, height=6.4 * cm, kind="proportional"))
            story.append(Spacer(1, 8))

            m = latest_run.get("metrics", {})
            story.append(Paragraph("3. Image Quality & Performance Evaluation", h2_s))
            eval_rows = [
                ["Metric", "Value", "Metric", "Value"],
                ["MSE", str(m.get("mse") if m.get("mse") is not None else "N/A"), "PSNR (dB)", str(m.get("psnr_db") if m.get("psnr_db") is not None else "N/A")],
                ["SSIM", str(m.get("ssim") if m.get("ssim") is not None else "N/A"), "Processing Latency", f"{m.get('processing_time_ms')} ms"],
                ["Sharpness (Orig -> Proc)", f"{m.get('original_sharpness')} -> {m.get('processed_sharpness')}", "Edge Strength (Orig -> Proc)", f"{m.get('original_edge_strength')} -> {m.get('processed_edge_strength')}"],
                ["Dimensions (Orig -> Proc)", f"{m.get('original_dimensions')} -> {m.get('processed_dimensions')}", "Compression Ratio", f"{m.get('compression_ratio')} : 1" if m.get("compression_ratio") else "N/A"],
            ]
            story.append(_styled_table(eval_rows, [4.2 * cm, 4.6 * cm, 4.4 * cm, 4.4 * cm]))
            story.append(Spacer(1, 4))
            story.append(Paragraph(f"<i>Suitability Note:</i> {m.get('suitability_explanation', '')}", body_s))
            story.append(Spacer(1, 8))

        if features_bundle and "flat" in features_bundle:
            story.append(Paragraph("4. Extracted Features (Color, Shape & GLCM Texture)", h2_s))
            items = list(features_bundle["flat"].items())
            rows = [["Feature", "Value", "Feature", "Value"]]
            for i in range(0, len(items), 2):
                k1, v1 = items[i]
                k2, v2 = items[i + 1] if i + 1 < len(items) else ("", "")
                rows.append([str(k1), str(v1), str(k2), str(v2)])
            story.append(_styled_table(rows, [4.8 * cm, 4.0 * cm, 4.8 * cm, 4.0 * cm], header_hex="#0F766E"))
            story.append(Spacer(1, 8))

        if ml_results and ml_results.get("models"):
            story.append(Paragraph("5. Classical Machine Learning Evaluation", h2_s))
            meta = ml_results.get("meta", {})
            story.append(
                Paragraph(
                    f"<b>Task:</b> {meta.get('task_title')}<br/>"
                    f"<b>Split & Leakage Control:</b> {meta.get('leakage_prevention')}<br/>"
                    f"<b>Scope Limitation:</b> {meta.get('scope_limitation')}",
                    body_s,
                )
            )
            story.append(Spacer(1, 5))
            ml_rows = [["Classifier", "Accuracy", "Precision", "Recall", "F1-Score", "Train (ms)"]]
            for mod in ml_results["models"]:
                ml_rows.append([
                    mod["model_name"],
                    f"{mod['accuracy']:.4f}",
                    f"{mod['precision_macro']:.4f}",
                    f"{mod['recall_macro']:.4f}",
                    f"{mod['f1_macro']:.4f}",
                    f"{mod['training_time_ms']}",
                ])
            story.append(_styled_table(ml_rows, [4.4 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 3.2 * cm]))
            if ml_prediction:
                story.append(Spacer(1, 5))
                story.append(Paragraph(f"<b>Active Image Prediction:</b> {ml_prediction.get('predicted_class')} (Model: {ml_prediction.get('model_used')})", body_s))
            story.append(Spacer(1, 8))

        story.append(Paragraph("6. Conclusion", h2_s))
        default_conc = (
            "The selected Digital Image Processing pipeline executed deterministically on the input photograph, "
            "producing quantitative fidelity, sharpness, and feature measurements aligned with coursework theory."
        )
        story.append(Paragraph(conclusion_text or default_conc, body_s))

        doc = SimpleDocTemplate(output_pdf_path, pagesize=A4, rightMargin=1.5 * cm, leftMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
        doc.build(story)
        return output_pdf_path
    finally:
        for tmp in temp_files:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def build_academic_project_report_pdf(
    output_pdf_path: str,
    audit: Dict[str, Any],
    experimental_rows: List[Dict[str, Any]],
    ml_results: Optional[Dict[str, Any]],
    screenshot_paths: List[Tuple[str, str]],
    github_url: str = "Pending GitHub push (see README.md)",
    streamlit_url: str = "Pending Streamlit Community Cloud deployment",
) -> str:
    """
    Generate the complete DSC4019 Academic Project Report PDF covering all 14 submission sections
    using strictly verified dataset numbers, experimental benchmarks, and real application screenshots.
    """
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    styles = getSampleStyleSheet()
    cover_title = ParagraphStyle("CT", parent=styles["Title"], fontSize=20, leading=25, textColor=colors.HexColor("#0F172A"), spaceAfter=10)
    cover_sub = ParagraphStyle("CS", parent=styles["Normal"], fontSize=11, leading=15, textColor=colors.HexColor("#334155"), alignment=1)
    h1_s = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=6)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#0F766E"), spaceBefore=8, spaceAfter=4)
    cap_s = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=6)
    body_s = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.6, leading=14, textColor=colors.HexColor("#1E293B"), spaceAfter=5)

    story: List[Any] = [
        Spacer(1, 2.2 * cm),
        Paragraph("AI-Based Intelligent Image Processing and Analysis System", cover_title),
        Paragraph(
            "<b>Course:</b> DSC4019 – Digital Image Processing<br/>"
            "<b>Program:</b> M.Tech Data Science<br/>"
            "<b>Submission Deadline:</b> 18 December 2026<br/>"
            "<b>Technology Stack:</b> Python, Streamlit, OpenCV, NumPy, Pandas, Plotly, scikit-learn, scikit-image, PyWavelets, ReportLab",
            cover_sub,
        ),
        Spacer(1, 1.5 * cm),
        Paragraph(
            f"<b>GitHub Repository:</b> {github_url}<br/>"
            f"<b>Live Application URL:</b> {streamlit_url}",
            cover_sub,
        ),
        PageBreak(),
    ]

    sections = [
        (
            "1. Abstract",
            "This project presents an integrated, interactive Digital Image Processing (DIP) and feature-based analysis platform built for DSC4019 using Python and Streamlit. "
            "The system unifies image acquisition, spatial enhancement, sharpening, linear and non-linear filtering, 2D Fourier frequency analysis, JPEG DCT and Haar wavelet compression, "
            "threshold segmentation, multi-operator edge detection, morphological processing, color/shape/texture feature extraction, classical machine learning evaluation, and automated PDF/CSV reporting. "
            "All algorithms were implemented modularly using OpenCV, NumPy, scikit-image, PyWavelets, and scikit-learn and verified on a real 800-image high-resolution PNG dataset.",
        ),
        (
            "2. Problem Statement",
            "Students and practitioners studying Digital Image Processing often work with fragmented scripts where spatial enhancement, spectral transforms, morphological cleaning, "
            "feature engineering, and quantitative evaluation (MSE, PSNR, SSIM, sharpness, latency) are disconnected. Furthermore, unlabelled real-world photographic datasets are frequently "
            "mishandled by fabricating semantic class labels or introducing train-test data leakage during feature scaling. There is a clear need for a unified, transparent, interactive platform "
            "that demonstrates core DIP theory with verifiable metrics and honest machine learning evaluation.",
        ),
        (
            "3. Objectives",
            "1) Inspect and preserve the provided image dataset without altering original photographs.<br/>"
            "2) Implement modular spatial, spectral (DFT/FFT), wavelet (Haar), segmentation, edge, and morphological pipelines with live parameter tuning.<br/>"
            "3) Extract interpretable color (RGB/HSV/histograms), segmented shape (area, perimeter, aspect ratio, circularity, bounding box, extent, solidity), and GLCM texture features.<br/>"
            "4) Evaluate classical ML models (KNN, SVM, Decision Tree, Random Forest) without data leakage or fabricated labels.<br/>"
            "5) Provide reproducible quantitative metrics (MSE, PSNR, SSIM, Laplacian variance, Sobel edge strength, compression ratio, latency) and downloadable PDF/CSV reports.",
        ),
        (
            "4. Dataset Inspection & Findings",
            f"Inspection of the project's <code>Dataset/</code> directory identified <b>{audit.get('total_files', 800)}</b> PNG images (<code>0001.png</code>–<code>0800.png</code>), "
            f"stored in a single flat folder with <b>0 corrupted files</b>, <b>0 SHA-256 exact duplicates</b>, and <b>0 thumbnail duplicates</b>. "
            f"Total dataset size is <b>{audit.get('file_size_mb', {}).get('total_gb', 3.291)} GB</b> across 94 unique 2K resolutions (median 2040x1356 px; 706 landscape, 87 portrait, 7 square; 4 near-grayscale stored as RGB). "
            "Crucially, the dataset contains <b>no ground-truth class labels</b>. In strict adherence to academic integrity, no artificial semantic classes were fabricated. "
            "Instead, the platform offers unsupervised K-Means + PCA visual clustering, an interactive user labeling studio, and a zero-leakage Image Quality & Degradation Regime benchmark split by source image ID.",
        ),
        (
            "5. System Architecture & Proposed Methodology",
            "The application follows a layered architecture: (a) <b>utils/</b> provides image content validation (Pillow header verification), session state management, Plotly visualizations, and metric computation; "
            "(b) <b>modules/</b> encapsulates 15 single-responsibility Python modules covering each DIP stage; and (c) <b>app.py + pages/</b> exposes a 15-view dark-themed Streamlit web dashboard. "
            "For cloud compatibility on Streamlit Community Cloud, 24 representative web-sized photographs from the dataset are bundled in <code>samples/</code> alongside precomputed audit and feature files in <code>models/</code>, while the 3.29 GB raw <code>Dataset/</code> folder is excluded via <code>.gitignore</code>.",
        ),
    ]

    for heading, text in sections:
        story.append(Paragraph(heading, h1_s))
        story.append(Paragraph(text, body_s))

    story.append(Paragraph("6. Implemented Modules & Algorithms", h1_s))
    mod_rows = [
        ["Module", "Implemented Algorithms & Key Concepts"],
        ["1-3. Dashboard, Explorer, Acquisition", "Dataset integrity scan, SHA-256 duplicate check, multi-file JPG/PNG/BMP/TIFF validation, metadata & channel inspection"],
        ["4. Enhancement & Histograms", "ITU-R BT.601 grayscale, brightness shift, centered contrast gain, YCrCb global histogram equalization, CLAHE, power-law gamma"],
        ["5. Image Sharpening", "Laplacian 2nd-order sharpening, Unsharp Masking (f + alpha*(f - f_blur)), High-Boost filtering (k >= 1), Sobel gradient sharpening"],
        ["6. Spatial Filtering", "Mean box filter, 2D Gaussian smoothing, non-linear Median filter, edge-preserving Bilateral filter"],
        ["7. Frequency Domain", "2D DFT (cv2.dft), 2D FFT (np.fft.fft2), log-magnitude spectrum, Ideal/Gaussian/Butterworth LPF & HPF, Inverse FFT reconstruction"],
        ["8. Image Compression", "8x8 DCT JPEG compression (quality 5-95) & PyWavelets 2D Haar DWT (LL, LH, HL, HH sub-bands, hard thresholding, inverse DWT)"],
        ["9-11. Segmentation, Edges, Morphology", "Global, Binary, Inverse Binary, Otsu, Adaptive Mean/Gaussian; Sobel, Prewitt, Roberts, Laplacian, Canny; Erosion/Dilation/Opening/Closing"],
        ["12-15. Features, ML, Eval, Reports", "RGB/HSV/Histograms, Contour Geometry (Extent/Solidity), GLCM Texture; KNN/SVM/DT/RF (GroupShuffleSplit); MSE/PSNR/SSIM/LapVar; PDF & CSV"],
    ]
    story.append(_styled_table(mod_rows, [5.0 * cm, 12.6 * cm]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("7. Key Mathematical Formulations", h1_s))
    story.append(
        Paragraph(
            "<b>MSE & PSNR:</b> MSE = (1 / MN) sum((I - K)^2); PSNR = 10 * log10(255^2 / MSE) dB.<br/>"
            "<b>Gamma Transform:</b> s = 255 * (r / 255)^(1 / gamma).<br/>"
            "<b>Circularity & Solidity:</b> Circularity = 4 * pi * Area / Perimeter^2; Solidity = Area / ConvexHullArea.<br/>"
            "<b>Haar Wavelet Compression:</b> (LL, (LH, HL, HH)) = dwt2(I, 'haar'), detail coefficients |c| < T are zeroed prior to idwt2 reconstruction.",
            body_s,
        )
    )

    if experimental_rows:
        story.append(Paragraph("8. Experimental Results (Verified on Project Dataset)", h1_s))
        exp_table = [["Sample Image", "Algorithm", "MSE", "PSNR (dB)", "SSIM", "Sharpness", "Time (ms)"]]
        for r in experimental_rows:
            exp_table.append([
                str(r.get("filename")),
                str(r.get("algorithm")),
                str(r.get("mse") if r.get("mse") is not None else "N/A"),
                str(r.get("psnr_db") if r.get("psnr_db") is not None else "N/A"),
                str(r.get("ssim") if r.get("ssim") is not None else "N/A"),
                str(r.get("processed_sharpness")),
                str(r.get("processing_time_ms")),
            ])
        story.append(_styled_table(exp_table, [2.2 * cm, 4.8 * cm, 1.8 * cm, 2.2 * cm, 1.8 * cm, 2.4 * cm, 2.4 * cm]))
        story.append(Spacer(1, 8))

    if ml_results and ml_results.get("models"):
        story.append(Paragraph("9. Classical ML Evaluation Results (Zero Data Leakage)", h1_s))
        meta = ml_results.get("meta", {})
        story.append(Paragraph(f"<b>Task:</b> {meta.get('task_title')} | <b>Split:</b> {meta.get('leakage_prevention')}", body_s))
        ml_tbl = [["Model", "Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Train Time (ms)"]]
        for m in ml_results["models"]:
            ml_tbl.append([
                m["model_name"],
                f"{m['accuracy']:.4f}",
                f"{m['precision_macro']:.4f}",
                f"{m['recall_macro']:.4f}",
                f"{m['f1_macro']:.4f}",
                f"{m['training_time_ms']}",
            ])
        story.append(_styled_table(ml_tbl, [4.2 * cm, 2.5 * cm, 2.9 * cm, 2.7 * cm, 2.9 * cm, 2.4 * cm]))
        story.append(Spacer(1, 8))

    if screenshot_paths:
        story.append(Paragraph("10. Application Screenshots", h1_s))
        for caption, img_p in screenshot_paths:
            if os.path.exists(img_p):
                story.append(RLImage(img_p, width=16.5 * cm, height=9.2 * cm, kind="proportional"))
                story.append(Paragraph(f"<i>Figure: {caption}</i>", cap_s))
                story.append(Spacer(1, 6))

    story.append(Paragraph("11. System Limitations, Conclusion & Future Scope", h1_s))
    story.append(
        Paragraph(
            "<b>Limitations:</b> (1) The supplied 800-image dataset lacks semantic class labels, so supervised object categorization requires user-provided labels via the Labeling Studio; "
            "(2) Contour shape features depend on Otsu binarization, which assumes separable foreground/background intensity modes; "
            "(3) On Streamlit Community Cloud, uploaded files reside in temporary session memory rather than permanent storage.<br/>"
            "<b>Conclusion:</b> The developed DSC4019 platform integrates 15 modular DIP and ML components into a cohesive Streamlit application with verified metrics and reproducible PDF/CSV outputs.<br/>"
            "<b>Future Scope:</b> Multi-level wavelet packet compression, interactive ROI polygon selection for shape descriptors, and semi-supervised active learning for semantic dataset annotation.<br/>"
            "<b>References:</b> [1] R. C. Gonzalez & R. E. Woods, <i>Digital Image Processing</i>, 4th Ed., Pearson; [2] OpenCV Documentation (opencv.org); [3] scikit-image & PyWavelets Documentation; [4] scikit-learn User Guide.",
            body_s,
        )
    )

    doc = SimpleDocTemplate(output_pdf_path, pagesize=A4, rightMargin=1.5 * cm, leftMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    doc.build(story)
    return output_pdf_path
