# Page 11: Feature Extraction (Color, Shape, Texture)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from modules.feature_extraction import extract_features
from modules.reporting import features_to_csv_bytes
from utils.image_utils import bgr_to_rgb, require_active_record
from utils.visualizations import render_page_header

st.set_page_config(page_title="Feature Extraction", layout="wide")
render_page_header(
    "11. Feature Extraction (Color, Shape & GLCM Texture)",
    "Extract RGB/HSV stats, segmented contour shape values, and GLCM texture features.",
)

rec = require_active_record("Feature Extraction")
bgr = rec["bgr"]

with st.expander("Which Features Need Segmentation?", expanded=True):
    st.markdown(
        """
        - **Color Features (No Segmentation Needed):** Mean/Std RGB, HSV values, and 16-bin histograms use all pixels directly.
        - **GLCM Texture Features (No Segmentation Needed):** Contrast, Homogeneity, Energy, and Correlation come from gray-level pixel pairs across the image.
        - **Shape Features (Segmentation Needed):** Area, Perimeter, Aspect Ratio, Circularity, Bounding Box, Extent, and Solidity need a segmented foreground object first (done here using Otsu thresholding and contours).
        """
    )

bundle, overlay = extract_features(bgr, return_overlay=True)
entry = {"filename": rec["filename"]}
entry.update(bundle)
st.session_state["extracted_features"][rec["image_id"]] = entry

col_vis, col_hist = st.columns(2)
with col_vis:
    if overlay is not None:
        st.image(
            bgr_to_rgb(overlay),
            caption=f"Contour Overlay (Blue = Main Contour, Pink = Convex Hull, Yellow = Box) · {bundle['processing_time_ms']} ms",
            width="stretch",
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
        yaxis_title="Frequency",
        margin=dict(l=25, r=20, t=42, b=35),
    )
    st.plotly_chart(fig, width="stretch")

t1, t2, t3 = st.columns(3)
with t1:
    st.subheader("Colour Features")
    st.dataframe(pd.DataFrame(bundle["color"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)
with t2:
    st.subheader("Shape Features")
    st.dataframe(pd.DataFrame(bundle["shape"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)
with t3:
    st.subheader("Texture Features (GLCM)")
    st.dataframe(pd.DataFrame(bundle["texture"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)

all_rows = []
for iid, val in st.session_state["extracted_features"].items():
    row = {"image_id": iid, "filename": val["filename"]}
    row.update(val["flat"])
    all_rows.append(row)

csv_bytes = features_to_csv_bytes(all_rows)
st.download_button(
    label="Export Features to CSV",
    data=csv_bytes,
    file_name="extracted_features.csv",
    mime="text/csv",
    type="primary",
)
