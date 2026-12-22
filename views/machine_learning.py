# Machine Learning & Pattern Analysis Studio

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

rec = require_active_record("ml")
audit = get_dataset_audit(MODELS_DIR, DATASET_DIR, SAMPLES_DIR)

render_page_header(
    "Machine Learning",
    "Explore visual clusters, label custom categories, and benchmark classical classifiers without data leakage.",
    rec=rec,
)

st.caption(
    f"Dataset note: {audit.get('total_files', 800)} PNG photos in `Dataset/` have no ground-truth category labels. "
    "Use K-Means clustering, assign custom labels, or run the image-quality regime benchmark split strictly by source image ID."
)

tab_super, tab_cluster, tab_label = st.tabs([
    "Supervised Benchmark (KNN / SVM / DT / RF)",
    "K-Means + PCA Clustering",
    "Custom Labeling",
])

with tab_super:
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    task_choice = c1.selectbox(
        "Classification Task",
        ["Image Quality & Degradation Regimes", "Custom User-Labeled Classes"],
    )
    test_ratio = c2.slider("Test Split", 0.20, 0.40, 0.25, 0.05)
    max_src = c3.slider("Source Photos", 12, 36, 24, 4)

    if st.button("Train & Compare Classifiers", type="primary"):
        with st.spinner("Extracting features and training models..."):
            try:
                if task_choice == "Image Quality & Degradation Regimes":
                    res = train_dip_regime_models(SAMPLES_DIR, DATASET_DIR, MODELS_DIR, max_source_images=max_src, test_size=test_ratio)
                else:
                    res = train_custom_labeled_models(MODELS_DIR, SAMPLES_DIR, DATASET_DIR, test_size=test_ratio)
                st.session_state["ml_results"] = res
            except Exception as err:
                st.error(str(err))

    ml_res = st.session_state.get("ml_results")
    if ml_res:
        meta = ml_res["meta"]
        st.caption(f"{meta['task_title']} · Train: {meta['train_samples']} | Test: {meta['test_samples']} · {meta['leakage_prevention']}")

        tbl_rows = []
        for m in ml_res["models"]:
            tbl_rows.append({
                "Classifier": m["model_name"],
                "Accuracy": round(m["accuracy"], 4),
                "Precision": round(m["precision_macro"], 4),
                "Recall": round(m["recall_macro"], 4),
                "F1-Score": round(m["f1_macro"], 4),
                "Train (ms)": m["training_time_ms"],
            })
        st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(plot_ml_comparison(ml_res["models"]), width="stretch")
        with g2:
            best_mod = next((m for m in ml_res["models"] if m["model_name"] == meta["best_model"]), ml_res["models"][0])
            st.plotly_chart(
                plot_confusion_matrix(best_mod["confusion_matrix"], meta["class_names"], title=f"Confusion Matrix ({best_mod['model_name']})"),
                width="stretch",
            )

        if st.button("Classify Active Image"):
            try:
                pred = predict_with_trained_model(rec["bgr"], MODELS_DIR)
                st.session_state["ml_predictions"][rec["image_id"]] = pred
                st.success(f"Prediction: **{pred['predicted_class']}** ({pred['model_used']})")
                st.json(pred["probabilities_pct"])
                st.caption(pred["scope_limitation"])
            except Exception as err:
                st.error(str(err))

with tab_cluster:
    k_val = st.slider("Clusters (K)", 2, 8, 4, 1)
    if st.button("Run K-Means & PCA", type="primary"):
        with st.spinner("Clustering features..."):
            st.session_state["last_clustering"] = run_unsupervised_clustering(MODELS_DIR, SAMPLES_DIR, n_clusters=k_val)

    cl = st.session_state.get("last_clustering")
    if cl:
        m1, m2, m3 = st.columns(3)
        m1.metric("Images", cl["n_images"])
        m2.metric("Silhouette", cl["silhouette_score"])
        m3.metric("PCA Variance", f"{sum(cl['pca_explained_variance_pct']):.1f}%")

        pts_df = pd.DataFrame(cl["points"])
        pts_df["cluster"] = pts_df["cluster"].astype(str)
        fig_pca = px.scatter(
            pts_df,
            x="pca_x",
            y="pca_y",
            color="cluster",
            hover_data=["filename", "colorfulness", "glcm_contrast"],
            labels={"pca_x": f"PC1 ({cl['pca_explained_variance_pct'][0]}%)", "pca_y": f"PC2 ({cl['pca_explained_variance_pct'][1]}%)"},
        )
        fig_pca.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#0D1117", height=360)
        st.plotly_chart(fig_pca, width="stretch")
        st.dataframe(pd.DataFrame(cl["cluster_summaries"]), width="stretch", hide_index=True)

with tab_label:
    st.write("Assign labels to sample images (`models/custom_labels.csv`). Need at least 2 classes with 3+ images each.")
    samples = list_sample_images()
    if samples:
        c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
        lbl_file = c1.selectbox("Sample Photo", [s["filename"] for s in samples])
        lbl_text = c2.text_input("Class Label", placeholder="e.g. Nature, Building, Animal")
        if c3.button("Save Label", type="primary") and lbl_text.strip():
            labels_dict = save_custom_label(MODELS_DIR, lbl_file, lbl_text.strip())
            st.success(f"Saved '{lbl_text.strip()}' for {lbl_file} ({len(labels_dict)} total).")

        chosen_sample = next(s for s in samples if s["filename"] == lbl_file)
        st.image(chosen_sample["path"], caption=lbl_file, width=300)

    dist = audit.get("custom_label_distribution", {})
    if dist:
        st.dataframe(pd.DataFrame(dist.items(), columns=["Class", "Count"]), width="stretch", hide_index=True)
