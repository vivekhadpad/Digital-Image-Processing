"""Page 11: Feature Extraction (Color, Segmented Shape with Extent/Solidity, GLCM Texture)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.feature_extraction import extract_features
from modules.reporting import features_to_csv_bytes
from utils.image_utils import bgr_to_rgb, require_active_record
from utils.visualizations import render_page_header

st.set_page_config(page_title="Feature Extraction · VisionLab AI", layout="wide")
render_page_header(
    "11. Feature Extraction (Color, Shape & GLCM Texture)",
    "Extract RGB/HSV color descriptors, segmented contour shape geometry (Extent, Solidity, Circularity), and GLCM texture features.",
)

rec = require_active_record("Feature Extraction")
bgr = rec["bgr"]

with st.expander("Which Features Require Segmentation? (Methodology Note)", expanded=True):
    st.markdown(
        """
        - **Color Features (No Segmentation Required):** Mean/Std RGB, HSV statistics, and 16-bin color histograms are computed globally over all image pixels.
        - **GLCM Texture Features (No Segmentation Required):** Gray-Level Co-occurrence Matrix (*Contrast, Homogeneity, Energy, Correlation*) operates on a 32-level quantized grayscale intensity plane across offsets `d in {1, 3}` and angles `{0°, 45°, 90°, 135°}`.
        - **Shape Features (Segmentation Required):** *Contour Area, Perimeter, Aspect Ratio, Circularity (`4*pi*A / P^2`), Bounding Box, Extent (`Area / BBoxArea`), and Solidity (`Area / ConvexHullArea`)* require foreground/background segmentation first—implemented here using Otsu's automatic thresholding followed by connected contour detection.
        """
    )

bundle, overlay = extract_features(bgr, return_overlay=True)
st.session_state["extracted_features"][rec["image_id"]] = {"filename": rec["filename"], **bundle}

col_vis, col_hist = st.columns(2)
with col_vis:
    if overlay is not None:
        st.image(
            bgr_to_rgb(overlay),
            caption=f"Otsu Contour Overlay (Blue = Largest Contour, Pink = Convex Hull, Yellow = Bounding Box) · {bundle['processing_time_ms']} ms",
            width='stretch',
        )

with col_hist:
    ch = bundle["color_histogram_16bin"]
    fig = go.Figure()
    for name, color in [("red", "#EF4444"), ("green", "#10B981"), ("blue", "#38BDF8")]:
        fig.add_trace(go.Bar(name=name.title(), x=ch["bins"], y=ch[name], marker_color=color))
    fig.update_layout(
        title="16-Bin Normalized Color Histogram",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#131B2B",
        plot_bgcolor="#0B0F17",
        height=340,
        xaxis_title="Intensity Bin",
        yaxis_title="Normalized Frequency",
        margin=dict(l=25, r=20, t=42, b=35),
    )
    st.plotly_chart(fig, width='stretch')

t1, t2, t3 = st.columns(3)
with t1:
    st.subheader("Colour Features")
    st.dataframe(pd.DataFrame(bundle["color"].items(), columns=["Descriptor", "Value"]), width='stretch', hide_index=True)
with t2:
    st.subheader("Shape Features (Segmented)")
    st.dataframe(pd.DataFrame(bundle["shape"].items(), columns=["Descriptor", "Value"]), width='stretch', hide_index=True)
with t3:
    st.subheader("Texture Features (GLCM)")
    st.dataframe(pd.DataFrame(bundle["texture"].items(), columns=["Descriptor", "Value"]), width='stretch', hide_index=True)

all_rows = [
    {"image_id": iid, "filename": val["filename"], **val["flat"]}
    for iid, val in st.session_state["extracted_features"].items()
]
csv_bytes = features_to_csv_bytes(all_rows)
st.download_button(
    label="Export Extracted Features to CSV",
    data=csv_bytes,
    file_name="extracted_features.csv",
    mime="text/csv",
    type="primary",
)
