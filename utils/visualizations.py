# Studio UI styling, interactive before-after curtain slider, pixel difference map, and Plotly charts

import base64
import cv2
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from utils.image_utils import (
    bgr_to_rgb,
    commit_pipeline_step,
    encode_png_bytes,
    record_processing_run,
)

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 3.3rem;
    padding-bottom: 2rem;
    max-width: 1420px;
}

.studio-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-bottom: 0.85rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid #21262D;
}

.studio-title {
    font-size: 1.38rem;
    font-weight: 700;
    color: #F0F6FC;
    letter-spacing: -0.01em;
    margin: 0;
}

.studio-sub {
    font-size: 0.84rem;
    color: #8B949E;
    margin: 0.15rem 0 0 0;
}

.pipeline-strip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    flex-wrap: wrap;
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 8px;
    padding: 0.38rem 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #C9D1D9;
}

.pipe-chip {
    background: #21262D;
    color: #58A6FF;
    padding: 0.12rem 0.45rem;
    border-radius: 4px;
}

div[data-testid="stMetric"] {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
}

div[data-testid="stMetricLabel"] {
    color: #8B949E;
    font-size: 0.78rem;
}

div[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    color: #F0F6FC;
}
</style>
"""


def inject_custom_css():
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)


def render_page_header(title, subtitle, rec=None):
    inject_custom_css()
    pipe_html = ""
    if rec is not None:
        steps = rec.get("pipeline_steps", [])
        chips = [f"<span class='pipe-chip'>{rec['filename']}</span>"]
        for step in steps[-3:]:
            chips.append(f"<span>&rarr;</span><span class='pipe-chip'>{step}</span>")
        if len(steps) > 3:
            chips.insert(1, f"<span>&rarr; +{len(steps) - 3}</span>")
        pipe_html = f"<div class='pipeline-strip'>{''.join(chips)}</div>"

    html = f"""
    <div class="studio-topbar">
        <div>
            <div class="studio-title">{title}</div>
            <div class="studio-sub">{subtitle}</div>
        </div>
        {pipe_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _to_base64_png(bgr, max_w=900):
    # Resize large previews lightly so wipe-slider HTML loads instantly
    h, w = bgr.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        bgr = cv2.resize(bgr, (max_w, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_wipe_slider(before_bgr, after_bgr, before_label="Input", after_label="Output"):
    if before_bgr.shape[:2] != after_bgr.shape[:2]:
        after_bgr = cv2.resize(after_bgr, (before_bgr.shape[1], before_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    b64_before = _to_base64_png(before_bgr)
    b64_after = _to_base64_png(after_bgr)
    h, w = before_bgr.shape[:2]
    aspect_h = max(280, min(520, int(round(720 * (h / float(max(1, w)))))))

    html = f"""
    <div id="wrap" style="position:relative;width:100%;height:{aspect_h}px;background:#090C10;border:1px solid #30363D;border-radius:8px;overflow:hidden;user-select:none;">
      <img src="data:image/png;base64,{b64_after}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain;" />
      <div id="clip" style="position:absolute;inset:0;width:50%;overflow:hidden;border-right:2px solid #58A6FF;">
        <img id="beforeImg" src="data:image/png;base64,{b64_before}" style="position:absolute;top:0;left:0;height:100%;object-fit:contain;" />
      </div>
      <div style="position:absolute;top:10px;left:12px;background:rgba(13,17,23,0.8);color:#E6EDF3;padding:3px 8px;border-radius:4px;font:12px Inter,sans-serif;border:1px solid #30363D;">{before_label}</div>
      <div style="position:absolute;top:10px;right:12px;background:rgba(13,17,23,0.8);color:#58A6FF;padding:3px 8px;border-radius:4px;font:12px Inter,sans-serif;border:1px solid #30363D;">{after_label}</div>
      <input id="slider" type="range" min="0" max="100" value="50" style="position:absolute;bottom:12px;left:50%;transform:translateX(-50%);width:65%;accent-color:#58A6FF;cursor:ew-resize;" />
    </div>
    <script>
      const wrap = document.getElementById('wrap');
      const clip = document.getElementById('clip');
      const beforeImg = document.getElementById('beforeImg');
      const slider = document.getElementById('slider');
      function syncWidth() {{
        beforeImg.style.width = wrap.clientWidth + 'px';
      }}
      syncWidth();
      window.addEventListener('resize', syncWidth);
      slider.addEventListener('input', () => {{
        clip.style.width = slider.value + '%';
      }});
    </script>
    """
    components.html(html, height=aspect_h + 14)


def compute_difference_heatmap(before_bgr, after_bgr):
    diff = cv2.absdiff(before_bgr, after_bgr)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    mean_delta = round(float(diff_gray.mean()), 2)
    max_delta = int(diff_gray.max())

    # Amplify small differences so compression/sharpening changes become clearly visible
    scaled = cv2.normalize(diff_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    return heatmap, mean_delta, max_delta


def render_metrics_panel(metrics):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MSE", str(metrics["mse"]) if metrics.get("mse") is not None else "N/A")
    c2.metric("PSNR (dB)", str(metrics["psnr_db"]) if metrics.get("psnr_db") is not None else "N/A")
    c3.metric("SSIM", str(metrics["ssim"]) if metrics.get("ssim") is not None else "N/A")
    c4.metric("Sharpness", f"{metrics.get('original_sharpness')} -> {metrics.get('processed_sharpness')}")
    c5.metric("Latency", f"{metrics.get('processing_time_ms')} ms")

    st.caption(
        f"Dimensions: `{metrics.get('original_dimensions')}` -> `{metrics.get('processed_dimensions')}` · "
        f"Edge strength: `{metrics.get('original_edge_strength')}` -> `{metrics.get('processed_edge_strength')}` · "
        f"{metrics.get('suitability_explanation', '')}"
    )


def render_before_after(original_bgr, processed_bgr, orig_caption="Input", proc_caption="Output", download_filename="processed_output.png"):
    c1, c2 = st.columns(2)
    with c1:
        st.image(bgr_to_rgb(original_bgr), caption=orig_caption, width="stretch")
    with c2:
        st.image(bgr_to_rgb(processed_bgr), caption=proc_caption, width="stretch")

    st.download_button(
        label="Download PNG",
        data=encode_png_bytes(processed_bgr),
        file_name=download_filename,
        mime="image/png",
    )


def render_studio_canvas(
    rec,
    processed_bgr,
    module_name,
    algorithm_label,
    params,
    metrics,
    explanation="",
    extra_bgr=None,
    extra_caption="Auxiliary View",
    show_histograms=False,
    download_name="output.png",
):
    # Action bar above visual tabs
    b1, b2, b3 = st.columns([1.2, 1.2, 1.0])
    if b1.button("Commit to Pipeline", key=f"commit_{module_name}_{algorithm_label}", type="primary", width="stretch"):
        commit_pipeline_step(rec, processed_bgr, algorithm_label)
        record_processing_run(rec, module_name, algorithm_label, params, processed_bgr, metrics, explanation)
        st.success(f"Applied '{algorithm_label}' to working image.")
        st.rerun()

    if b2.button("Log to Evaluation", key=f"log_{module_name}_{algorithm_label}", width="stretch"):
        record_processing_run(rec, module_name, algorithm_label, params, processed_bgr, metrics, explanation)
        st.toast("Saved to evaluation history.")

    b3.download_button(
        label="Download PNG",
        data=encode_png_bytes(processed_bgr),
        file_name=download_name,
        mime="image/png",
        width="stretch",
    )

    tab_names = ["Wipe Compare", "Side-by-Side", "Pixel Difference", "Metrics"]
    if extra_bgr is not None:
        tab_names.append(extra_caption)
    if show_histograms:
        tab_names.append("Histograms")

    tabs = st.tabs(tab_names)
    orig_bgr = rec["bgr"]

    with tabs[0]:
        render_wipe_slider(orig_bgr, processed_bgr, before_label="Input", after_label=algorithm_label)

    with tabs[1]:
        c1, c2 = st.columns(2)
        c1.image(bgr_to_rgb(orig_bgr), caption="Input", width="stretch")
        c2.image(bgr_to_rgb(processed_bgr), caption=algorithm_label, width="stretch")

    with tabs[2]:
        if orig_bgr.shape[:2] == processed_bgr.shape[:2]:
            heatmap, mean_d, max_d = compute_difference_heatmap(orig_bgr, processed_bgr)
            st.image(bgr_to_rgb(heatmap), caption=f"Amplified Pixel Difference | Mean delta: {mean_d} | Max delta: {max_d}", width="stretch")
        else:
            st.info("Pixel difference map requires matching input and output dimensions.")

    with tabs[3]:
        render_metrics_panel(metrics)

    idx = 4
    if extra_bgr is not None:
        with tabs[idx]:
            st.image(bgr_to_rgb(extra_bgr), caption=extra_caption, width="stretch")
        idx += 1

    if show_histograms:
        with tabs[idx]:
            h1, h2 = st.columns(2)
            h1.plotly_chart(plot_rgb_and_gray_histogram(orig_bgr, "Input Histogram"), width="stretch")
            h2.plotly_chart(plot_rgb_and_gray_histogram(processed_bgr, "Output Histogram"), width="stretch")


def plot_rgb_and_gray_histogram(bgr, title="RGB & Luminance Histogram"):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bins = np.arange(256)
    fig = go.Figure()

    channels = [(0, "Blue", "#58A6FF"), (1, "Green", "#3FB950"), (2, "Red", "#F85149")]
    for ch_idx, name, color in channels:
        hist = cv2.calcHist([bgr], [ch_idx], None, [256], [0, 256]).flatten()
        fig.add_trace(go.Scatter(x=bins, y=hist, mode="lines", name=name, line=dict(color=color, width=1.6)))

    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    fig.add_trace(go.Scatter(x=bins, y=hist_gray, mode="lines", name="Grayscale", line=dict(color="#E6EDF3", width=1.5, dash="dot")))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#0D1117",
        height=310,
        margin=dict(l=30, r=20, t=40, b=30),
        xaxis_title="Intensity (0-255)",
        yaxis_title="Pixel Count",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_ml_comparison(models):
    names = [m["model_name"] for m in models]
    fig = go.Figure()
    metrics_list = [
        ("accuracy", "Accuracy", "#58A6FF"),
        ("precision_macro", "Precision", "#3FB950"),
        ("recall_macro", "Recall", "#D29922"),
        ("f1_macro", "F1-Score", "#A371F7"),
    ]
    for key, label, color in metrics_list:
        scores = [round(m[key] * 100.0, 2) for m in models]
        fig.add_trace(go.Bar(name=label, x=names, y=scores, marker_color=color))

    fig.update_layout(
        title="Model Performance Comparison (%)",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#0D1117",
        height=340,
        yaxis=dict(range=[0, 105], title="Score (%)"),
        margin=dict(l=30, r=20, t=42, b=30),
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
        paper_bgcolor="#161B22",
        plot_bgcolor="#0D1117",
        height=350,
        margin=dict(l=30, r=20, t=42, b=30),
    )
    return fig
