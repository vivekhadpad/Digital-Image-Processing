# Main Streamlit application entrypoint using grouped st.navigation

import streamlit as st
from utils.image_utils import init_session_state

st.set_page_config(
    page_title="AI-Based Intelligent Image Processing & Analysis System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

pages = {
    "Workspace": [
        st.Page("views/dashboard.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("views/dataset_explorer.py", title="Dataset Explorer", icon=":material/photo_library:"),
        st.Page("views/image_acquisition.py", title="Image Acquisition", icon=":material/upload_file:"),
    ],
    "Spatial Studio": [
        st.Page("views/image_enhancement.py", title="Enhancement & Histograms", icon=":material/tune:"),
        st.Page("views/image_sharpening.py", title="Image Sharpening", icon=":material/auto_fix_high:"),
        st.Page("views/spatial_filtering.py", title="Spatial Filtering", icon=":material/blur_on:"),
    ],
    "Spectral & Compression": [
        st.Page("views/frequency_analysis.py", title="Frequency Analysis", icon=":material/graphic_eq:"),
        st.Page("views/image_compression.py", title="Compression & Wavelets", icon=":material/compress:"),
    ],
    "Vision & Morphology": [
        st.Page("views/segmentation.py", title="Segmentation", icon=":material/contrast:"),
        st.Page("views/edge_detection.py", title="Edge Detection", icon=":material/timeline:"),
        st.Page("views/morphology.py", title="Morphology", icon=":material/grid_view:"),
    ],
    "Features, ML & Reports": [
        st.Page("views/feature_extraction.py", title="Feature Extraction", icon=":material/analytics:"),
        st.Page("views/machine_learning.py", title="Machine Learning", icon=":material/model_training:"),
        st.Page("views/evaluation.py", title="Evaluation History", icon=":material/speed:"),
        st.Page("views/reports.py", title="Reports & Exports", icon=":material/description:"),
    ],
}

pg = st.navigation(pages, expanded=True)
pg.run()
