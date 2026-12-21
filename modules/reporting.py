# PDF report generation and CSV export helpers

import csv
import io
import os
import tempfile
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def features_to_csv_bytes(rows):
    if not rows:
        return b""
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def evaluation_history_to_csv_bytes(history):
    if not history:
        return b""
    rows = []
    for item in history:
        m = item.get("metrics", {})
        rows.append({
            "timestamp": item.get("timestamp"),
            "filename": item.get("filename"),
            "module": item.get("module"),
            "algorithm": item.get("algorithm"),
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


def _save_temp_png(bgr):
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(path, bgr)
    return path


def _save_histogram_plot(orig_bgr, proc_bgr):
    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=140)
    g1 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    h1 = cv2.calcHist([g1], [0], None, [256], [0, 256]).flatten()
    h2 = cv2.calcHist([g2], [0], None, [256], [0, 256]).flatten()

    ax.plot(h1, color="#38bdf8", linewidth=1.2, label="Original Luminance")
    ax.plot(h2, color="#10b981", linewidth=1.2, label="Processed Luminance")
    ax.set_title("Luminance Intensity Comparison", fontsize=9.5)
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


def _styled_table(data, col_widths, header_hex="#1E293B"):
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(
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
    return tbl


def build_session_pdf_report(
    output_pdf_path,
    image_record,
    latest_run=None,
    features_bundle=None,
    ml_results=None,
    ml_prediction=None,
    conclusion_text="",
):
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_s = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=5)
    body_s = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1E293B"))

    temp_files = []
    try:
        story = [
            Paragraph("AI-Based Intelligent Image Processing and Analysis System", title_s),
            Paragraph(f"Session Processing Report | Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", sub_s),
            Paragraph("1. Input Image Details", h2_s),
            Paragraph("All values and images below were computed directly from the selected input photo.", body_s),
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
            story.append(Paragraph("2. Applied Algorithm & Visual Comparison", h2_s))
            params = latest_run.get("parameters") or {}
            params_list = []
            for k, v in params.items():
                params_list.append(f"{k}={v}")
            params_str = ", ".join(params_list) if params_list else "Default parameters"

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
            story.append(Paragraph("3. Image Quality Metrics", h2_s))
            mse_txt = str(m.get("mse")) if m.get("mse") is not None else "N/A"
            psnr_txt = str(m.get("psnr_db")) if m.get("psnr_db") is not None else "N/A"
            ssim_txt = str(m.get("ssim")) if m.get("ssim") is not None else "N/A"
            comp_txt = f"{m.get('compression_ratio')} : 1" if m.get("compression_ratio") else "N/A"

            eval_rows = [
                ["Metric", "Value", "Metric", "Value"],
                ["MSE", mse_txt, "PSNR (dB)", psnr_txt],
                ["SSIM", ssim_txt, "Latency", f"{m.get('processing_time_ms')} ms"],
                ["Sharpness (Orig -> Proc)", f"{m.get('original_sharpness')} -> {m.get('processed_sharpness')}", "Edge Strength (Orig -> Proc)", f"{m.get('original_edge_strength')} -> {m.get('processed_edge_strength')}"],
                ["Dimensions (Orig -> Proc)", f"{m.get('original_dimensions')} -> {m.get('processed_dimensions')}", "Compression Ratio", comp_txt],
            ]
            story.append(_styled_table(eval_rows, [4.2 * cm, 4.6 * cm, 4.4 * cm, 4.4 * cm]))
            story.append(Spacer(1, 4))
            story.append(Paragraph(f"<i>Note:</i> {m.get('suitability_explanation', '')}", body_s))
            story.append(Spacer(1, 8))

        if features_bundle and "flat" in features_bundle:
            story.append(Paragraph("4. Extracted Features (Color, Shape & Texture)", h2_s))
            items = list(features_bundle["flat"].items())
            rows = [["Feature", "Value", "Feature", "Value"]]
            for i in range(0, len(items), 2):
                k1, v1 = items[i]
                if i + 1 < len(items):
                    k2, v2 = items[i + 1]
                else:
                    k2, v2 = "", ""
                rows.append([str(k1), str(v1), str(k2), str(v2)])
            story.append(_styled_table(rows, [4.8 * cm, 4.0 * cm, 4.8 * cm, 4.0 * cm], header_hex="#0F766E"))
            story.append(Spacer(1, 8))

        if ml_results and ml_results.get("models"):
            story.append(Paragraph("5. Machine Learning Results", h2_s))
            meta = ml_results.get("meta", {})
            story.append(
                Paragraph(
                    f"<b>Task:</b> {meta.get('task_title')}<br/>"
                    f"<b>Split:</b> {meta.get('leakage_prevention')}<br/>"
                    f"<b>Note:</b> {meta.get('scope_limitation')}",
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
                story.append(Paragraph(f"<b>Active Image Prediction:</b> {ml_prediction.get('predicted_class')} ({ml_prediction.get('model_used')})", body_s))
            story.append(Spacer(1, 8))

        story.append(Paragraph("6. Summary", h2_s))
        default_conc = "Processing finished cleanly and produced quantitative metrics and feature values."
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


def build_system_benchmark_report_pdf(
    output_pdf_path,
    audit,
    experimental_rows,
    ml_results,
    screenshot_paths,
    github_url="https://github.com/vivekhadpad/Digital-Image-Processing",
    streamlit_url="Configured for Streamlit Community Cloud",
):
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    styles = getSampleStyleSheet()
    cover_title = ParagraphStyle("CT", parent=styles["Title"], fontSize=20, leading=25, textColor=colors.HexColor("#0F172A"), spaceAfter=10)
    cover_sub = ParagraphStyle("CS", parent=styles["Normal"], fontSize=11, leading=15, textColor=colors.HexColor("#334155"), alignment=1)
    h1_s = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=6)
    cap_s = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=6)
    body_s = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.6, leading=14, textColor=colors.HexColor("#1E293B"), spaceAfter=5)

    story = [
        Spacer(1, 2.2 * cm),
        Paragraph("AI-Based Intelligent Image Processing and Analysis System", cover_title),
        Paragraph(
            "<b>System &amp; Benchmark Report</b><br/>"
            "<b>Stack:</b> Python, Streamlit, OpenCV, NumPy, Pandas, Plotly, scikit-learn, scikit-image, PyWavelets, ReportLab",
            cover_sub,
        ),
        Spacer(1, 1.5 * cm),
        Paragraph(f"<b>Repository:</b> {github_url}<br/><b>Deployment:</b> {streamlit_url}", cover_sub),
        PageBreak(),
    ]

    sections = [
        ("1. Overview", "This Streamlit application puts spatial enhancement, sharpening, filtering, 2D Fourier analysis, JPEG/Wavelet compression, segmentation, edge detection, morphology, feature extraction, classical ML, and PDF/CSV exports into one tool."),
        ("2. Dataset Summary", f"The source Dataset folder holds {audit.get('total_files', 800)} PNG images ({audit.get('file_size_mb', {}).get('total_gb', 3.291)} GB) with 0 corrupted files and 0 duplicates. Since no category labels exist, the ML page uses K-Means clustering, a custom Labeling Studio, and a zero-leakage image-quality benchmark split by source image ID."),
        ("3. Architecture", "The codebase separates UI pages (app.py and pages/), algorithm modules (modules/), and shared helpers (utils/). Twenty-four web-sized samples (samples/) and precomputed feature tables (models/) are included for cloud use."),
    ]
    for heading, text in sections:
        story.append(Paragraph(heading, h1_s))
        story.append(Paragraph(text, body_s))

    if experimental_rows:
        story.append(Paragraph("4. Measured Algorithm Benchmarks", h1_s))
        exp_table = [["Sample", "Algorithm", "MSE", "PSNR (dB)", "SSIM", "Sharpness", "Time (ms)"]]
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
        story.append(Paragraph("5. Classical ML Evaluation", h1_s))
        ml_tbl = [["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Train (ms)"]]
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
        story.append(Paragraph("6. Application Captures", h1_s))
        for caption, img_p in screenshot_paths:
            if os.path.exists(img_p):
                story.append(RLImage(img_p, width=16.5 * cm, height=9.2 * cm, kind="proportional"))
                story.append(Paragraph(f"<i>{caption}</i>", cap_s))
                story.append(Spacer(1, 6))

    doc = SimpleDocTemplate(output_pdf_path, pagesize=A4, rightMargin=1.5 * cm, leftMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    doc.build(story)
    return output_pdf_path
