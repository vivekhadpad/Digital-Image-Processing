# Dark UI styling, side-by-side image comparisons, metric cards, and Plotly charts

import cv2
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.image_utils import bgr_to_rgb, encode_png_bytes

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1380px; }
.hero-header {
    background: #131B2B; border: 1px solid #26334D; border-left: 4px solid #38BDF8;
    border-radius: 10px; padding: 1.1rem 1.35rem; margin-bottom: 1.25rem;
}
.hero-title { font-size: 1.45rem; font-weight: 700; color: #F8FAFC; margin: 0 0 0.25rem 0; }
.hero-subtitle { font-size: 0.88rem; color: #94A3B8; margin: 0; }
.info-card {
    background: #131B2B; border: 1px solid #26334D; border-radius: 10px;
    padding: 0.9rem 1.1rem; margin-bottom: 0.85rem;
}
.info-card h4 { margin: 0 0 0.35rem 0; font-size: 0.95rem; color: #38BDF8; }
.info-card p { margin: 0; font-size: 0.86rem; color: #CBD5E1; }
div[data-testid="stMetric"] {
    background: #131B2B; border: 1px solid #26334D; border-radius: 10px; padding: 0.75rem 0.95rem;
}
div[data-testid="stMetricLabel"] { color: #94A3B8; font-size: 0.8rem; }
div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-size: 1.35rem; color: #F8FAFC; }
</style>
"""


def inject_custom_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(title, subtitle):
    inject_custom_css()
    html = f"""
    <div class="hero-header">
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_before_after(original_bgr, processed_bgr, orig_caption="Original Image", proc_caption="Processed Image", download_filename="processed_output.png"):
    c1, c2 = st.columns(2)
    with c1:
        st.image(bgr_to_rgb(original_bgr), caption=orig_caption, width="stretch")
    with c2:
        st.image(bgr_to_rgb(processed_bgr), caption=proc_caption, width="stretch")

    st.download_button(
        label="Download Processed Image (PNG)",
        data=encode_png_bytes(processed_bgr),
        file_name=download_filename,
        mime="image/png",
        type="primary",
    )


def render_metrics_panel(metrics):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MSE", str(metrics["mse"]) if metrics.get("mse") is not None else "N/A")
    c2.metric("PSNR (dB)", str(metrics["psnr_db"]) if metrics.get("psnr_db") is not None else "N/A")
    c3.metric("SSIM", str(metrics["ssim"]) if metrics.get("ssim") is not None else "N/A")
    c4.metric("Sharpness (Lap. Var)", str(metrics.get("processed_sharpness", "N/A")))
    c5.metric("Latency (ms)", str(metrics.get("processing_time_ms", "N/A")))

    st.caption(
        f"**Dimensions:** `{metrics.get('original_dimensions')}` -> `{metrics.get('processed_dimensions')}` | "
        f"**Edge Strength:** `{metrics.get('original_edge_strength')}` -> `{metrics.get('processed_edge_strength')}` | "
        f"**Note:** {metrics.get('suitability_explanation', '')}"
    )


def plot_rgb_and_gray_histogram(bgr, title="RGB & Luminance Histogram"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bins = np.arange(256)
    fig = go.Figure()

    channels = [(0, "Blue", "#38BDF8"), (1, "Green", "#10B981"), (2, "Red", "#EF4444")]
    for ch_idx, name, color in channels:
        hist = cv2.calcHist([bgr], [ch_idx], None, [256], [0, 256]).flatten()
        fig.add_trace(go.Scatter(x=bins, y=hist, mode="lines", name=name, line=dict(color=color, width=1.6)))

    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    fig.add_trace(go.Scatter(x=bins, y=hist_gray, mode="lines", name="Grayscale", line=dict(color="#E2E8F0", width=1.6, dash="dot")))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#131B2B",
        plot_bgcolor="#0B0F17",
        height=320,
        margin=dict(l=30, r=20, t=42, b=30),
        xaxis_title="Pixel Intensity (0-255)",
        yaxis_title="Pixel Count",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_ml_comparison(models):
    names = []
    for m in models:
        names.append(m["model_name"])

    fig = go.Figure()
    metrics_list = [
        ("accuracy", "Accuracy", "#38BDF8"),
        ("precision_macro", "Precision", "#10B981"),
        ("recall_macro", "Recall", "#F59E0B"),
        ("f1_macro", "F1-Score", "#818CF8"),
    ]
    for key, label, color in metrics_list:
        scores = []
        for m in models:
            scores.append(round(m[key] * 100.0, 2))
        fig.add_trace(go.Bar(name=label, x=names, y=scores, marker_color=color))

    fig.update_layout(
        title="Model Performance Comparison (%)",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#131B2B",
        plot_bgcolor="#0B0F17",
        height=350,
        yaxis=dict(range=[0, 105], title="Score (%)"),
        margin=dict(l=30, r=20, t=45, b=30),
    )
    return fig


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    fig = px.imshow(
        cm,
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        title=title,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131B2B",
        plot_bgcolor="#0B0F17",
        height=360,
        margin=dict(l=30, r=20, t=45, b=30),
    )
    return fig
