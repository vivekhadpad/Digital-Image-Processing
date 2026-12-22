# Feature Extraction Studio

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from modules.feature_extraction import extract_features
from modules.reporting import features_to_csv_bytes
from utils.image_utils import bgr_to_rgb, require_active_record
from utils.visualizations import render_page_header

rec = require_active_record("features")
bgr = rec["bgr"]

render_page_header(
    "Feature Extraction",
    "Compute color descriptors, segmented contour shape geometry, and GLCM texture features.",
    rec=rec,
)

bundle, overlay = extract_features(bgr, return_overlay=True)
entry = {"filename": rec["filename"]}
entry.update(bundle)
st.session_state["extracted_features"][rec["image_id"]] = entry

with st.popover("Segmentation Dependency Note"):
    st.markdown(
        "- **Color & GLCM Texture** are computed directly over image intensities without segmentation.\n"
        "- **Shape Features** (area, perimeter, aspect ratio, circularity, extent, solidity, bounding box) require foreground segmentation first, performed here via Otsu thresholding and contour extraction."
    )

col_vis, col_hist = st.columns([1.1, 1.2])
with col_vis:
    if overlay is not None:
        st.image(
            bgr_to_rgb(overlay),
            caption=f"Contour Overlay (Blue = Main Contour, Pink = Convex Hull, Yellow = BBox) · {bundle['processing_time_ms']} ms",
            width="stretch",
        )

with col_hist:
    ch = bundle["color_histogram_16bin"]
    fig = go.Figure()
    for name, color in [("red", "#F85149"), ("green", "#3FB950"), ("blue", "#58A6FF")]:
        fig.add_trace(go.Bar(name=name.title(), x=ch["bins"], y=ch[name], marker_color=color))
    fig.update_layout(
        title="16-Bin Color Histogram",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#0D1117",
        height=330,
        xaxis_title="Bin",
        yaxis_title="Frequency",
        margin=dict(l=25, r=20, t=40, b=35),
    )
    st.plotly_chart(fig, width="stretch")

t1, t2, t3 = st.columns(3)
with t1:
    st.subheader("Color")
    st.dataframe(pd.DataFrame(bundle["color"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)
with t2:
    st.subheader("Shape (Segmented)")
    st.dataframe(pd.DataFrame(bundle["shape"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)
with t3:
    st.subheader("Texture (GLCM)")
    st.dataframe(pd.DataFrame(bundle["texture"].items(), columns=["Feature", "Value"]), width="stretch", hide_index=True)

all_rows = []
for iid, val in st.session_state["extracted_features"].items():
    row = {"image_id": iid, "filename": val["filename"]}
    row.update(val["flat"])
    all_rows.append(row)

st.download_button(
    label="Export Features (CSV)",
    data=features_to_csv_bytes(all_rows),
    file_name="extracted_features.csv",
    mime="text/csv",
    type="primary",
)
