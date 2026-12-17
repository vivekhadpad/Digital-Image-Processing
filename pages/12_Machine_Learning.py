"""Page 12: Machine Learning Analysis (Dataset Audit, Clustering, and Classical ML)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.classification import (
    get_dataset_audit,
    predict_with_trained_model,
    run_unsupervised_clustering,
    save_custom_label,
    train_custom_labeled_models,
    train_dip_regime_models,
)
from utils.image_utils import DATASET_DIR, MODELS_DIR, SAMPLES_DIR, list_sample_images, require_active_record
from utils.visualizations import plot_confusion_matrix, plot_ml_comparison, render_page_header

st.set_page_config(page_title="Machine Learning · VisionLab AI", layout="wide")
render_page_header(
    "12. Machine Learning Analysis & Dataset Audit",
    "Honest label verification, unsupervised K-Means + PCA visual exploration, and leakage-free KNN / SVM / Decision Tree / Random Forest evaluation.",
)

rec = require_active_record("Machine Learning")
audit = get_dataset_audit(MODELS_DIR, DATASET_DIR, SAMPLES_DIR)

st.warning(
    f"**Dataset Label Audit:** The supplied `Dataset/` folder contains **{audit.get('total_files', 800)} PNG photographs** "
    "in a flat directory with **no ground-truth semantic class labels**. Rather than fabricating semantic classes or accuracy scores, "
    "this module provides (1) unsupervised K-Means clustering for visual grouping, (2) a Labeling Studio for real user-assigned classes, "
    "and (3) a zero-leakage **Image Quality & Degradation Regime** classification benchmark split strictly by source image ID (`GroupShuffleSplit`)."
)

tab_cluster, tab_label, tab_super = st.tabs([
    "1. Unsupervised Clustering (K-Means + PCA)",
    "2. Custom Labeling Studio",
    "3. Supervised Classification (KNN / SVM / DT / RF)",
])

with tab_cluster:
    k_val = st.slider("Number of Visual Clusters (K)", 2, 8, 4, 1)
    if st.button("Run K-Means Clustering & 2D PCA", type="primary"):
        with st.spinner("Scaling features and running K-Means + PCA..."):
            cl = run_unsupervised_clustering(MODELS_DIR, SAMPLES_DIR, n_clusters=k_val)
            st.session_state["last_clustering"] = cl

    cl = st.session_state.get("last_clustering")
    if cl:
        m1, m2, m3 = st.columns(3)
        m1.metric("Clustered Images", cl["n_images"])
        m2.metric("Silhouette Score", cl["silhouette_score"])
        m3.metric("PCA Variance (PC1+PC2)", f"{sum(cl['pca_explained_variance_pct']):.1f}%")

        pts_df = pd.DataFrame(cl["points"])
        pts_df["cluster"] = pts_df["cluster"].astype(str)
        fig_pca = px.scatter(
            pts_df,
            x="pca_x",
            y="pca_y",
            color="cluster",
            hover_data=["filename", "colorfulness", "glcm_contrast"],
            title="2D PCA Projection of Extracted Color, Shape & GLCM Features",
            labels={"pca_x": f"PC1 ({cl['pca_explained_variance_pct'][0]}%)", "pca_y": f"PC2 ({cl['pca_explained_variance_pct'][1]}%)"},
        )
        fig_pca.update_layout(template="plotly_dark", paper_bgcolor="#131B2B", plot_bgcolor="#0B0F17", height=380)
        st.plotly_chart(fig_pca, width='stretch')
        st.dataframe(pd.DataFrame(cl["cluster_summaries"]), width='stretch', hide_index=True)

with tab_label:
    st.write("Assign genuine semantic labels to sample dataset photographs (persisted in `models/custom_labels.csv`). Label at least **2 classes with >= 3 images each** to enable custom semantic training.")
    samples = list_sample_images()
    if samples:
        c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
        lbl_file = c1.selectbox("Sample Photograph", [s["filename"] for s in samples])
        lbl_text = c2.text_input("Semantic Class Label", placeholder="e.g. Nature, Architecture, Wildlife")
        if c3.button("Save Label", type="primary") and lbl_text.strip():
            labels_dict = save_custom_label(MODELS_DIR, lbl_file, lbl_text.strip())
            st.success(f"Saved label `{lbl_text.strip()}` for `{lbl_file}` (total labeled: {len(labels_dict)}).")

        chosen_sample = next(s for s in samples if s["filename"] == lbl_file)
        st.image(chosen_sample["path"], caption=lbl_file, width=320)

    dist = audit.get("custom_label_distribution", {})
    if dist:
        st.dataframe(pd.DataFrame(dist.items(), columns=["Class Label", "Count"]), width='stretch', hide_index=True)

with tab_super:
    task_choice = st.radio(
        "Select Classification Task",
        [
            "Image Quality & Degradation Regimes (Ground Truth · Zero Leakage)",
            "Custom User-Labeled Dataset Classes (requires >= 2 classes, >= 3 images each)",
        ],
    )
    c1, c2 = st.columns(2)
    test_ratio = c1.slider("Test Split Fraction", 0.20, 0.40, 0.25, 0.05)
    max_src = c2.slider("Source Photographs for Regime Benchmark", 12, 36, 24, 4)

    if st.button("Train & Compare KNN, SVM, Decision Tree, Random Forest", type="primary"):
        with st.spinner("Extracting features and evaluating 4 classifiers with Pipeline(StandardScaler)..."):
            try:
                if task_choice.startswith("Image Quality"):
                    res = train_dip_regime_models(SAMPLES_DIR, DATASET_DIR, MODELS_DIR, max_source_images=max_src, test_size=test_ratio)
                else:
                    res = train_custom_labeled_models(MODELS_DIR, SAMPLES_DIR, DATASET_DIR, test_size=test_ratio)
                st.session_state["ml_results"] = res
                st.success(f"Training complete. Best Model: {res['meta']['best_model']}")
            except Exception as exc:
                st.error(str(exc))

    ml_res = st.session_state.get("ml_results")
    if ml_res:
        meta = ml_res["meta"]
        st.info(
            f"**{meta['task_title']}** · Train samples: `{meta['train_samples']}` · Test samples: `{meta['test_samples']}` · "
            f"{meta['leakage_prevention']}\n\n*Scope Limitation:* {meta['scope_limitation']}"
        )

        tbl_df = pd.DataFrame([
            {
                "Model": m["model_name"],
                "Accuracy": round(m["accuracy"], 4),
                "Precision (Macro)": round(m["precision_macro"], 4),
                "Recall (Macro)": round(m["recall_macro"], 4),
                "F1-Score (Macro)": round(m["f1_macro"], 4),
                "Train Time (ms)": m["training_time_ms"],
            }
            for m in ml_res["models"]
        ])
        st.dataframe(tbl_df, width='stretch', hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(plot_ml_comparison(ml_res["models"]), width='stretch')
        with g2:
            best_mod = next((m for m in ml_res["models"] if m["model_name"] == meta["best_model"]), ml_res["models"][0])
            st.plotly_chart(
                plot_confusion_matrix(best_mod["confusion_matrix"], meta["class_names"], title=f"Confusion Matrix · {best_mod['model_name']}"),
                width='stretch',
            )

        if st.button("Predict Class for Active Workspace Image"):
            try:
                pred = predict_with_trained_model(rec["bgr"], MODELS_DIR)
                st.session_state["ml_predictions"][rec["image_id"]] = pred
                st.success(f"Predicted Class: **{pred['predicted_class']}** (via `{pred['model_used']}`)")
                st.json(pred["probabilities_pct"])
                st.caption(pred["scope_limitation"])
            except Exception as exc:
                st.error(str(exc))
