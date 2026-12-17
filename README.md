# AI-Based Intelligent Image Processing and Analysis System

**Course Code:** DSC4019 – Digital Image Processing  
**Program:** M.Tech Data Science  
**Submission Deadline:** 18 December 2026  
**Interface:** Streamlit (`streamlit run app.py`)  
**Stack:** Python · Streamlit · OpenCV · NumPy · Pandas · Matplotlib · Plotly · scikit-learn · scikit-image · PyWavelets · Pillow · ReportLab

---

## 1. Project Overview

This repository provides a complete, modular Digital Image Processing (DIP) and classical machine learning platform built with **Streamlit**. Users can explore the project's image dataset, upload single or multiple photographs (`JPG, JPEG, PNG, BMP, TIFF`), apply spatial and frequency-domain algorithms with live parameter controls, inspect quantitative image quality metrics, extract color/shape/texture features, run leakage-free classical ML evaluations, and export PDF analysis reports and CSV tables.

---

## 2. Project Architecture

```text
Digital Image Processing/
├── app.py                          # Main Streamlit Dashboard (Module 1)
├── requirements.txt                # Cloud & local dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Dark theme & upload limit config
├── modules/
│   ├── __init__.py
│   ├── acquisition.py              # Image upload & decoding helpers
│   ├── classification.py           # K-Means/PCA, Labeling, KNN/SVM/DT/RF
│   ├── compression.py              # JPEG DCT & PyWavelets Haar DWT
│   ├── dataset_analysis.py         # Directory audit, invalid & duplicate checks
│   ├── edge_detection.py           # Sobel, Prewitt, Roberts, Laplacian, Canny
│   ├── enhancement.py              # Grayscale, Brightness, Contrast, HE, CLAHE, Gamma
│   ├── evaluation.py               # Quality & performance metric bridge
│   ├── feature_extraction.py       # RGB/HSV, Shape (Extent/Solidity), GLCM Texture
│   ├── frequency.py                # 2D DFT, 2D FFT, LPF/HPF, IFFT reconstruction
│   ├── morphology.py               # Erosion, Dilation, Opening, Closing
│   ├── preprocessing.py            # Color space & histogram utilities
│   ├── reporting.py                # Session & Academic PDF + CSV reports
│   ├── segmentation.py             # Global, Binary, Inverse, Otsu, Adaptive
│   ├── sharpening.py               # Laplacian, Unsharp Mask, High-Boost, Sobel
│   └── spatial_filtering.py        # Mean, Gaussian, Median, Bilateral
├── utils/
│   ├── image_utils.py              # Cloud-safe paths & session state management
│   ├── metrics.py                  # MSE, PSNR, SSIM, Sharpness, Edge Strength
│   ├── validators.py               # Binary header & dimension validation
│   └── visualizations.py           # Dark CSS, Plotly charts, before/after UI
├── pages/
│   ├── 1_Dataset_Explorer.py
│   ├── 2_Image_Acquisition.py
│   ├── 3_Image_Enhancement.py
│   ├── 4_Image_Sharpening.py
│   ├── 5_Spatial_Filtering.py
│   ├── 6_Frequency_Analysis.py
│   ├── 7_Image_Compression.py
│   ├── 8_Segmentation.py
│   ├── 9_Edge_Detection.py
│   ├── 10_Morphology.py
│   ├── 11_Feature_Extraction.py
│   ├── 12_Machine_Learning.py
│   ├── 13_Evaluation.py
│   └── 14_Reports.py
├── samples/                        # 24 curated web-sized PNG samples for cloud demo
├── models/                         # Verified dataset_audit.json, dataset_features.csv, trained pipeline
├── outputs/                        # Temporary processed PNG outputs
└── reports/                        # Generated PDF reports & experimental figures
```

---

## 3. Dataset Inspection Summary

- **Original Dataset (`Dataset/`):** 800 PNG (`RGB`, 3-channel) high-resolution photographs (`0001.png`–`0800.png`), totaling **3.291 GB** across 94 resolutions (median `2040×1356`, 706 landscape, 87 portrait, 7 square).
- **Integrity:** 0 corrupted images, 0 exact SHA-256 duplicates, 0 thumbnail pixel duplicates.
- **Label Status:** No ground-truth semantic class labels exist in the directory. Accordingly, the ML module does **not** fabricate classes or accuracy scores; instead it offers:
  1. Unsupervised **K-Means + 2D PCA** visual clustering (`models/dataset_features.csv`),
  2. An interactive **Labeling Studio** (`models/custom_labels.csv`) to train supervised models on user-verified semantic classes, and
  3. A zero-leakage **Image Quality & Degradation Regime** classification benchmark split strictly by source image ID (`GroupShuffleSplit`).
- **Cloud Storage Strategy:** The raw 3.291 GB `Dataset/` folder is excluded from Git via `.gitignore`. Curated web-sized photographs from your dataset (`samples/`) and precomputed analytics (`models/`) ensure full cloud functionality on Streamlit Community Cloud.

---

## 4. Local Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 5. GitHub & Streamlit Community Cloud Deployment

1. **Initialize & Push to GitHub:**
   ```bash
   git init
   git branch -M main
   git add .
   git commit -m "Complete DSC4019 Streamlit Digital Image Processing System"
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   *(Verify `.gitignore` excludes `Dataset/`, `.venv/`, `__pycache__/`, and secrets.)*

2. **Deploy on Streamlit Community Cloud:**
   - Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
   - Click **New app**, select your repository, branch `main`, and main file path `app.py`.
   - Click **Deploy!** and verify image upload, processing modules, and PDF/CSV downloads on the live URL.
