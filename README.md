# VisionLab AI — Intelligent Image Processing & Analysis System

**VisionLab AI** is a standalone, modular computer vision and image-processing workbench built with **Python** and **Streamlit**. It unifies spatial enhancement, sharpening, linear/non-linear filtering, 2D Fourier spectral analysis, JPEG DCT & Haar Wavelet compression, thresholding segmentation, edge detection, mathematical morphology, quantitative feature extraction, classical machine learning, and automated PDF/CSV reporting inside a single interactive dark-themed interface.

---

## Application Previews

| Main Analytics Dashboard | Image Enhancement & Histograms |
|---|---|
| ![Main Dashboard](assets/screenshots/dashboard.png) | ![Image Enhancement](assets/screenshots/image_enhancement.png) |

| JPEG DCT & Haar Wavelet Compression | Feature Extraction & Contour Geometry |
|---|---|
| ![Image Compression](assets/screenshots/image_compression.png) | ![Feature Extraction](assets/screenshots/feature_extraction.png) |

---

## Core Capabilities & Workflow

1. **Workspace Dashboard (`app.py`)**
   - Displays dataset inventory statistics, top resolution distributions, saturation vs. GLCM texture contrast scatter plots, active session counts, and processing run history.
2. **Dataset Explorer (`pages/1_Dataset_Explorer.py`)**
   - Scans local image folders to report format counts, dimensions, channel modes, file size distributions, header-level corruption checks, and SHA-256 duplicate detection.
3. **Image Acquisition (`pages/2_Image_Acquisition.py`)**
   - Supports single and multi-file uploads (`JPG`, `JPEG`, `PNG`, `BMP`, `TIFF`) with `Pillow.verify()` binary content validation, dimension/size enforcement, and sample image selection.
4. **Spatial Enhancement & Histograms (`pages/3_Image_Enhancement.py`)**
   - ITU-R BT.601 grayscale conversion, brightness shift, centered contrast gain, YCrCb global histogram equalization, CLAHE, power-law gamma correction, and side-by-side RGB/luminance Plotly histograms.
5. **Sharpening (`pages/4_Image_Sharpening.py`)**
   - Laplacian second-order sharpening, unsharp masking, high-boost filtering, and Sobel gradient sharpening with live sharpness tracking.
6. **Spatial Filtering (`pages/5_Spatial_Filtering.py`)**
   - Mean (box), Gaussian, non-linear Median, and edge-preserving Bilateral filters with adjustable kernel sizes and sigmas.
7. **Frequency Domain Analysis (`pages/6_Frequency_Analysis.py`)**
   - 2D DFT (`cv2.dft`), 2D FFT (`np.fft.fft2`), log-magnitude spectrum visualization, Ideal/Gaussian/Butterworth low-pass and high-pass filtering, and Inverse FFT reconstruction.
8. **Image Compression & Wavelets (`pages/7_Image_Compression.py`)**
   - Real JPEG DCT quality scaling (`5–95`) with buffer vs. compressed byte ratios, plus 2D Haar Discrete Wavelet Transform (`PyWavelets`) displaying `LL`, `LH`, `HL`, and `HH` sub-bands with detail thresholding and inverse reconstruction.
9. **Segmentation, Edge Detection & Morphology (`pages/8`–`10`)**
   - Thresholding: Global, Binary, Inverse Binary, Otsu automatic, Adaptive Mean, and Adaptive Gaussian.
   - Edge operators: Sobel, Prewitt, Roberts Cross, Laplacian (with optional LoG smoothing), and Canny hysteresis detection.
   - Morphology: Erosion, Dilation, Opening, and Closing using Rectangular, Elliptical, or Cross structuring elements.
10. **Feature Extraction (`pages/11_Feature_Extraction.py`)**
    - Extracts RGB/HSV statistics and 16-bin color histograms, Otsu-segmented contour geometry (area, perimeter, aspect ratio, circularity, bounding box, extent, solidity), and 32-level GLCM texture descriptors (contrast, homogeneity, energy, correlation, dissimilarity) with CSV export.
11. **Classical Machine Learning (`pages/12_Machine_Learning.py`)**
    - Includes K-Means + 2D PCA visual exploration, an interactive labeling studio (`models/custom_labels.csv`), and leakage-free comparison of **K-Nearest Neighbours**, **Support Vector Machine**, **Decision Tree**, and **Random Forest** using scikit-learn `Pipeline(StandardScaler)` and `GroupShuffleSplit` on source image IDs.
12. **Quality Evaluation & Reporting (`pages/13`–`14`)**
    - Tracks MSE, PSNR, SSIM, Variance of Laplacian sharpness, Sobel edge strength, dimensions, file size, compression ratio, and execution latency. Exports session PDFs, feature/evaluation CSVs, and processed PNGs.

---

## Technical Architecture

```text
Digital-Image-Processing/
├── app.py                          # Main dashboard & session initialization
├── requirements.txt                # Python package dependencies
├── .gitignore
├── .streamlit/config.toml          # Dark theme & server upload settings
├── assets/screenshots/             # Live UI screenshots
├── modules/                        # 15 modular CV, ML, and reporting backends
├── utils/                          # Validators, metrics, Plotly visuals, session helpers
├── pages/                          # 14 interactive Streamlit views
├── samples/                        # 24 curated sample PNGs for instant cloud/local demo
├── models/                         # Precomputed dataset audit, feature table & trained pipeline
├── outputs/                        # Temporary processed image outputs
└── reports/                        # Generated PDF reports (incl. System_Benchmark_Report.pdf)
```

**Technology Stack:** Python, Streamlit, OpenCV (`opencv-python-headless`), NumPy, Pandas, Plotly, Matplotlib, scikit-learn, scikit-image, PyWavelets, Pillow, ReportLab.

---

## Dataset Profile & Verified Benchmarks

- **Source Image Collection:** 800 `PNG:RGB` photographs (`0001.png`–`0800.png`, 3.291 GB across 94 resolutions up to `2040×1356`, 0 corrupted files, 0 exact SHA-256 duplicates).
- **Cloud Storage Design:** To keep the repository lightweight and compatible with GitHub and Streamlit Community Cloud, the raw 3.291 GB `Dataset/` folder is excluded via `.gitignore`. Twenty-four representative web-sized samples (`samples/`) and precomputed feature/audit artifacts (`models/`) are bundled directly in the repository.
- **Measured ML Regime Benchmark (24 source images, `GroupShuffleSplit` 75/25 hold-out):**
  - Random Forest: Accuracy `0.8000`, Macro F1 `0.7986`
  - Decision Tree: Accuracy `0.8000`, Macro F1 `0.7887`
  - K-Nearest Neighbours: Accuracy `0.7333`, Macro F1 `0.7275`
  - Support Vector Machine: Accuracy `0.7333`, Macro F1 `0.7207`

---

## Installation & Local Usage

```bash
git clone https://github.com/vivekhadpad/Digital-Image-Processing.git
cd Digital-Image-Processing
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Load a sample image from `samples/` or upload `JPG`/`PNG`/`BMP`/`TIFF` files in **Image Acquisition**, run operations across the sidebar modules, and export CSV or PDF reports from **Reports**.

## Streamlit Community Cloud Deployment

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Select repository **`vivekhadpad/Digital-Image-Processing`**, branch **`main`**, and entry point **`app.py`**.
3. Deploy and verify file upload, image processing, and downloads on the live URL.

---

## Known Limitations

- **Unlabeled Source Dataset:** The bundled image collection contains no ground-truth semantic class labels. Supervised semantic classification requires user-supplied labels via the built-in Labeling Studio (`models/custom_labels.csv`); the default benchmark classifies controlled image-quality/degradation regimes (`Clean Original`, `Gaussian Blur`, `Additive Noise`, `JPEG Compression`, `Low Contrast`) rather than open-world object categories.
- **Segmentation Dependency for Shape Features:** Contour geometry descriptors (`area`, `perimeter`, `extent`, `solidity`, `circularity`) rely on global Otsu binarization, which performs best when foreground subjects contrast cleanly with the background.
- **Ephemeral Cloud Session Storage:** When hosted on Streamlit Community Cloud, uploaded images and session runs live in memory/temporary disk for the active session.
