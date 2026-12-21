# Dataset audit, K-Means + PCA clustering, custom labeling, and classical ML classification

import csv
import json
import os
import time
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from modules.feature_extraction import extract_features, feature_vector_from_flat

REGIME_FEATURE_KEYS = [
    "std_r", "std_g", "std_b",
    "hsv_sat_std", "hsv_val_std",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy",
    "glcm_correlation", "glcm_dissimilarity",
    "laplacian_variance", "canny_edge_density_pct",
    "high_freq_energy_ratio", "noise_mad_sigma",
]


def _compute_regime_features(bgr):
    bundle, _ = extract_features(bgr, max_dim_for_glcm=384, return_overlay=False)
    flat = bundle["flat"]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if max(gray.shape) > 384:
        scale = 384.0 / float(max(gray.shape))
        new_w = max(32, int(round(gray.shape[1] * scale)))
        new_h = max(32, int(round(gray.shape[0] * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Measure high-frequency energy outside the inner 15% center circle
    fshift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag2 = np.abs(fshift) ** 2
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r_cut = max(4, int(min(h, w) * 0.15))
    yy, xx = np.ogrid[:h, :w]
    low_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_cut ** 2)
    total_e = float(np.sum(mag2)) + 1e-9
    high_freq_ratio = float(np.sum(mag2[~low_mask])) / total_e

    # Estimate image noise level using a 3x3 high-pass kernel
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
    sigma_est = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * max(1, (w - 2) * (h - 2))))

    result = {}
    for k in REGIME_FEATURE_KEYS:
        if k in flat:
            result[k] = float(flat[k])
    result["high_freq_energy_ratio"] = round(high_freq_ratio, 5)
    result["noise_mad_sigma"] = round(sigma_est, 4)
    return result


def _apply_controlled_degradation(bgr, regime, rng):
    if regime == "Clean Original":
        return bgr.copy()
    if regime == "Gaussian Blur":
        return cv2.GaussianBlur(bgr, (7, 7), sigmaX=2.2, sigmaY=2.2)
    if regime == "Additive Noise":
        noise = rng.normal(0.0, 18.0, size=bgr.shape)
        return np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if regime == "JPEG Compression":
        _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 14])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if regime == "Low Contrast":
        mean_val = float(np.mean(bgr))
        return np.clip((bgr.astype(np.float32) - mean_val) * 0.42 + mean_val, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown regime: {regime}")


def load_custom_labels(model_dir):
    path = os.path.join(model_dir, "custom_labels.csv")
    labels = {}
    if not os.path.exists(path):
        return labels
    with open(path, "r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            fname = (row.get("filename") or "").strip()
            lbl = (row.get("label") or "").strip()
            if fname and lbl:
                labels[fname] = lbl
    return labels


def save_custom_label(model_dir, filename, label):
    os.makedirs(model_dir, exist_ok=True)
    labels = load_custom_labels(model_dir)
    clean_file = os.path.basename(filename.strip())
    clean_label = label.strip()

    if clean_label:
        labels[clean_file] = clean_label
    elif clean_file in labels:
        del labels[clean_file]

    path = os.path.join(model_dir, "custom_labels.csv")
    with open(path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["filename", "label"])
        for k in sorted(labels.keys()):
            writer.writerow([k, labels[k]])
    return labels


def get_dataset_audit(model_dir, dataset_dir, samples_dir):
    audit_path = os.path.join(model_dir, "dataset_audit.json")
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as fp:
            audit = json.load(fp)
    else:
        files = []
        folder = dataset_dir if os.path.isdir(dataset_dir) else samples_dir
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    files.append(f)
        audit = {
            "total_files": len(files),
            "subdirs": ["(root)"],
            "has_ground_truth_labels": False,
            "corrupted_count": 0,
            "exact_file_duplicates_count": 0,
        }

    custom_labels = load_custom_labels(model_dir)
    label_counts = {}
    for lbl in custom_labels.values():
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    sample_count = 0
    if os.path.isdir(samples_dir):
        for f in os.listdir(samples_dir):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                sample_count += 1

    audit["custom_labels_count"] = len(custom_labels)
    audit["custom_label_distribution"] = label_counts
    audit["available_sample_count"] = sample_count
    return audit


def run_unsupervised_clustering(model_dir, samples_dir, n_clusters=4):
    start = time.perf_counter()
    feat_csv = os.path.join(model_dir, "dataset_features.csv")

    if os.path.exists(feat_csv):
        df = pd.read_csv(feat_csv)
    else:
        rows = []
        if os.path.isdir(samples_dir):
            for fname in sorted(os.listdir(samples_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue
                img = cv2.imread(os.path.join(samples_dir, fname))
                if img is None:
                    continue
                bundle, _ = extract_features(img, max_dim_for_glcm=384, return_overlay=False)
                row = {"filename": fname}
                row.update(bundle["flat"])
                rows.append(row)
        df = pd.DataFrame(rows)

    if df.empty or len(df) < 4:
        raise ValueError("Need at least 4 images for clustering.")

    feature_cols = []
    for c in df.columns:
        if c != "filename" and pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    k = max(2, min(8, int(n_clusters), len(df) - 1))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, cluster_ids)) if len(set(cluster_ids)) > 1 else 0.0

    # Reduce features to 2D using PCA for scatter plotting
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    explained = []
    for v in pca.explained_variance_ratio_:
        explained.append(round(float(v) * 100.0, 2))

    custom_labels = load_custom_labels(model_dir)
    sample_set = set(os.listdir(samples_dir)) if os.path.isdir(samples_dir) else set()

    points = []
    for idx, row in df.iterrows():
        fname = str(row["filename"])
        points.append({
            "filename": fname,
            "has_preview": fname in sample_set,
            "cluster": int(cluster_ids[idx]),
            "pca_x": round(float(coords[idx, 0]), 4),
            "pca_y": round(float(coords[idx, 1]), 4),
            "custom_label": custom_labels.get(fname, ""),
            "colorfulness": round(float(row.get("colorfulness_index", 0.0)), 2),
            "glcm_contrast": round(float(row.get("glcm_contrast", 0.0)), 3),
            "hsv_sat_mean": round(float(row.get("hsv_sat_mean", 0.0)), 2),
        })

    cluster_summaries = []
    df_tmp = df.copy()
    df_tmp["cluster"] = cluster_ids
    for cid in range(k):
        sub = df_tmp[df_tmp["cluster"] == cid]
        reps = []
        for f in sub["filename"].tolist():
            if f in sample_set:
                reps.append(f)
            if len(reps) == 4:
                break
        if not reps:
            reps = sub["filename"].tolist()[:4]

        cluster_summaries.append({
            "cluster_id": cid,
            "count": int(len(sub)),
            "mean_brightness": round(float(sub["hsv_val_mean"].mean()), 1) if "hsv_val_mean" in sub else 0.0,
            "mean_saturation": round(float(sub["hsv_sat_mean"].mean()), 1) if "hsv_sat_mean" in sub else 0.0,
            "mean_glcm_contrast": round(float(sub["glcm_contrast"].mean()), 3) if "glcm_contrast" in sub else 0.0,
            "mean_edge_density": round(float(sub["canny_edge_density_pct"].mean()), 2) if "canny_edge_density_pct" in sub else 0.0,
            "representative_files": reps,
        })

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "n_images": int(len(df)),
        "n_clusters": k,
        "silhouette_score": round(sil, 4),
        "pca_explained_variance_pct": explained,
        "cluster_summaries": cluster_summaries,
        "points": points,
        "processing_time_ms": round(elapsed_ms, 2),
    }


def _evaluate_classifiers(X_train, X_test, y_train, y_test, class_names, feature_names):
    models = {
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "Support Vector Machine": SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    }

    results = []
    best_pipe = None
    best_name = ""
    best_f1 = -1.0
    rf_importances = []

    for name, clf in models.items():
        start = time.perf_counter()
        # Keep StandardScaler inside Pipeline so test data never leaks into scaling
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        train_ms = (time.perf_counter() - start) * 1000.0

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="macro", zero_division=0))
        rec = float(recall_score(y_test, preds, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, preds, labels=class_names).tolist()
        cls_rep = classification_report(y_test, preds, labels=class_names, output_dict=True, zero_division=0)

        per_class = {}
        for c in class_names:
            if c in cls_rep:
                per_class[c] = {
                    "precision": round(float(cls_rep[c]["precision"]), 4),
                    "recall": round(float(cls_rep[c]["recall"]), 4),
                    "f1": round(float(cls_rep[c]["f1-score"]), 4),
                    "support": int(cls_rep[c]["support"]),
                }

        results.append({
            "model_name": name,
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
            "confusion_matrix": cm,
            "per_class": per_class,
            "training_time_ms": round(train_ms, 2),
        })

        if name == "Random Forest":
            imps = pipe.named_steps["clf"].feature_importances_
            pairs = sorted(zip(feature_names, imps), key=lambda item: item[1], reverse=True)
            for feat_name, score in pairs[:10]:
                rf_importances.append({"feature": feat_name, "importance": round(float(score), 4)})

        if f1 > best_f1:
            best_f1 = f1
            best_pipe = pipe
            best_name = name

    return results, best_pipe, best_name, rf_importances


def train_dip_regime_models(samples_dir, dataset_dir, model_dir, max_source_images=36, test_size=0.25):
    start = time.perf_counter()
    if os.path.isdir(samples_dir) and len(os.listdir(samples_dir)) >= 12:
        source_dir = samples_dir
    else:
        source_dir = dataset_dir

    if not os.path.isdir(source_dir):
        raise FileNotFoundError("No image folder found for training.")

    all_files = []
    for f in sorted(os.listdir(source_dir)):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            all_files.append(f)

    if len(all_files) < 8:
        raise ValueError("Need at least 8 images to split train and test sets.")

    if len(all_files) > max_source_images:
        indices = np.linspace(0, len(all_files) - 1, max_source_images, dtype=int)
        selected_files = [all_files[i] for i in indices]
    else:
        selected_files = all_files

    regimes = ["Clean Original", "Gaussian Blur", "Additive Noise", "JPEG Compression", "Low Contrast"]
    rng = np.random.default_rng(42)

    X_rows = []
    y_rows = []
    group_ids = []

    for fname in selected_files:
        img = cv2.imread(os.path.join(source_dir, fname))
        if img is None:
            continue

        h, w = img.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / float(max(h, w))
            img = cv2.resize(img, (max(64, int(round(w * scale))), max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

        for regime in regimes:
            variant = _apply_controlled_degradation(img, regime, rng)
            feats = _compute_regime_features(variant)
            row_vec = [feats[k] for k in REGIME_FEATURE_KEYS]
            X_rows.append(row_vec)
            y_rows.append(regime)
            group_ids.append(fname)

    X = np.array(X_rows, dtype=np.float64)
    y = np.array(y_rows)
    groups = np.array(group_ids)

    # Split by source image ID so variations of one photo never sit in both train and test
    splitter = GroupShuffleSplit(n_splits=1, test_size=max(0.15, min(0.4, float(test_size))), random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_sources = len(set(groups[train_idx]))
    test_sources = len(set(groups[test_idx]))

    results, best_pipe, best_name, rf_importances = _evaluate_classifiers(
        X_train, X_test, y_train, y_test, regimes, REGIME_FEATURE_KEYS
    )

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(model_dir, "trained_pipeline.joblib"))
    meta = {
        "task_mode": "dip_quality_regime",
        "task_title": "Image Quality & Degradation Regime Classification",
        "best_model": best_name,
        "feature_keys": REGIME_FEATURE_KEYS,
        "class_names": regimes,
        "source_images_total": len(set(groups)),
        "train_source_images": train_sources,
        "test_source_images": test_sources,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "leakage_prevention": "GroupShuffleSplit on source image IDs prior to regime generation; StandardScaler fit strictly on train fold inside Pipeline.",
        "scope_limitation": f"Trained on {train_sources} source photos across 5 image-quality regimes; does not classify semantic object categories.",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(model_dir, "model_meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "meta": meta,
        "models": results,
        "feature_importances": rf_importances,
        "total_pipeline_time_ms": round(elapsed_ms, 2),
    }


def train_custom_labeled_models(model_dir, samples_dir, dataset_dir, test_size=0.25):
    start = time.perf_counter()
    labels_map = load_custom_labels(model_dir)
    if len(labels_map) < 8:
        raise ValueError(f"Need at least 8 labeled images across 2+ classes (currently {len(labels_map)}).")

    class_counts = {}
    for lbl in labels_map.values():
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    valid_classes = []
    for cls_name, cnt in sorted(class_counts.items()):
        if cnt >= 3:
            valid_classes.append(cls_name)

    if len(valid_classes) < 2:
        raise ValueError("Please label at least 2 classes with at least 3 images per class.")

    feat_csv = os.path.join(model_dir, "dataset_features.csv")
    cached_df = pd.read_csv(feat_csv).set_index("filename") if os.path.exists(feat_csv) else None

    feature_keys = [
        "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
        "hsv_hue_mean_deg", "hsv_sat_mean", "hsv_val_mean",
        "hsv_hue_std_deg", "hsv_sat_std", "hsv_val_std",
        "colorfulness_index", "contour_count", "contour_area_pct", "contour_perimeter_px",
        "aspect_ratio", "circularity", "glcm_contrast", "glcm_homogeneity",
        "glcm_energy", "glcm_correlation", "glcm_dissimilarity",
        "laplacian_variance", "canny_edge_density_pct",
    ]

    X_rows = []
    y_rows = []

    for fname, lbl in labels_map.items():
        if lbl not in valid_classes:
            continue
        if cached_df is not None and fname in cached_df.index:
            row_dict = cached_df.loc[fname].to_dict()
            X_rows.append(feature_vector_from_flat(row_dict, feature_keys))
            y_rows.append(lbl)
        else:
            p_sample = os.path.join(samples_dir, fname)
            p_data = os.path.join(dataset_dir, fname)
            target_p = p_sample if os.path.exists(p_sample) else p_data
            if os.path.exists(target_p):
                img = cv2.imread(target_p)
                if img is not None:
                    bundle, _ = extract_features(img, max_dim_for_glcm=384, return_overlay=False)
                    X_rows.append(feature_vector_from_flat(bundle["flat"], feature_keys))
                    y_rows.append(lbl)

    if len(X_rows) < 8:
        raise ValueError("Could not load features for at least 8 labeled images.")

    X = np.vstack(X_rows)
    y = np.array(y_rows)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=max(0.2, min(0.4, float(test_size))), stratify=y, random_state=42
    )

    results, best_pipe, best_name, rf_importances = _evaluate_classifiers(
        X_train, X_test, y_train, y_test, valid_classes, feature_keys
    )

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(model_dir, "trained_pipeline.joblib"))
    meta = {
        "task_mode": "custom_semantic_labels",
        "task_title": "User-Labeled Dataset Classification",
        "best_model": best_name,
        "feature_keys": feature_keys,
        "class_names": valid_classes,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "leakage_prevention": "Stratified train-test split done before fitting StandardScaler inside Pipeline.",
        "scope_limitation": f"Trained only on {len(X_rows)} user-labeled images across classes {valid_classes}.",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(model_dir, "model_meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "meta": meta,
        "models": results,
        "feature_importances": rf_importances,
        "total_pipeline_time_ms": round(elapsed_ms, 2),
    }


def predict_with_trained_model(bgr, model_dir):
    pipe_path = os.path.join(model_dir, "trained_pipeline.joblib")
    meta_path = os.path.join(model_dir, "model_meta.json")
    if not (os.path.exists(pipe_path) and os.path.exists(meta_path)):
        raise FileNotFoundError("No trained model found yet. Train models in Machine Learning first.")

    pipe = joblib.load(pipe_path)
    with open(meta_path, "r", encoding="utf-8") as fp:
        meta = json.load(fp)

    task_mode = meta.get("task_mode", "dip_quality_regime")
    feature_keys = meta["feature_keys"]

    if task_mode == "dip_quality_regime":
        feats = _compute_regime_features(bgr)
        vec = np.array([[feats[k] for k in feature_keys]], dtype=np.float64)
    else:
        bundle, _ = extract_features(bgr, max_dim_for_glcm=384, return_overlay=False)
        vec = feature_vector_from_flat(bundle["flat"], feature_keys).reshape(1, -1)

    pred_label = str(pipe.predict(vec)[0])
    probs_dict = {}
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(vec)[0]
        pairs = sorted(zip(pipe.classes_, probs), key=lambda item: item[1], reverse=True)
        for cls_name, prob in pairs:
            probs_dict[str(cls_name)] = round(float(prob) * 100.0, 2)

    return {
        "predicted_class": pred_label,
        "probabilities_pct": probs_dict,
        "model_used": meta.get("best_model"),
        "task_mode": task_mode,
        "task_title": meta.get("task_title"),
        "scope_limitation": meta.get("scope_limitation"),
    }
