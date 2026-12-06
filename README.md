<<<<<<< HEAD
# Face Mask Detection System

An end-to-end, privacy-first **two-stage deep learning application** that detects faces and classifies mask compliance into three categories: **`MASK`**, **`NO MASK`**, and **`INCORRECT MASK`** (with an **`UNCERTAIN`** fallback below the confidence threshold).

Built with **Python, TensorFlow/Keras, OpenCV (YuNet), scikit-learn, Matplotlib, and Streamlit**.

---

## Key Features
- **Two-Stage Vision Pipeline**: OpenCV YuNet ONNX CNN locates faces (including masked, crowded, and angled faces), followed by a batched 224×224 CNN classifier.
- **Leakage-Free Data Engineering**: Audits corrupt files and MD5/dHash duplicates, then splits by original `image_id` (70% Train / 15% Val / 15% Test) *before* cropping faces.
- **3-Model Comparison**: Custom Baseline CNN vs. MobileNetV2 (transfer + fine-tuning) vs. EfficientNetB0 (transfer + fine-tuning), trained with balanced class weights, Dropout, EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint.
- **Explainability & Stress Testing**: Grad-CAM attention heatmaps and hard-case evaluations (low light, side/narrow faces, crowds, lower-face occlusion).
- **Accessible 5-Page Web App**: `Home`, `Detect` (Image / Video / Consent-Gated Live Webcam), `Dashboard`, `Model Performance`, and `About & Privacy`.
- **Privacy by Design**: Zero face recognition, zero identity tracking, zero saved uploads/frames/crops (RAM-only processing), and explicit webcam consent notice.

---

## Folder Structure

```text
Facce_Mask_Detection/
├── .streamlit/
│   └── config.toml                 # White & Dark Blue theme defaults
├── app/
│   ├── streamlit_app.py            # Main multipage entry point & sidebar
│   ├── components/
│   │   ├── consent_gate.py         # Explicit webcam privacy consent gate
│   │   ├── session_state.py        # In-memory anonymous session analytics
│   │   └── ui_theme.py             # White/Dark Blue CSS & accessible badges
│   └── views/
│       ├── home.py                 # Home page
│       ├── detect.py               # Image / Video / Webcam detection studio
│       ├── dashboard.py            # Session-only anonymous analytics
│       ├── model_performance.py    # Real Colab metrics, plots & Grad-CAM
│       └── about_privacy.py        # Dataset attribution & privacy charter
├── src/
│   ├── config.py                   # Paths, class names, semantic colors, thresholds
│   ├── data/
│   │   ├── eda_and_clean.py        # Corrupt check, MD5/dHash duplicates, XML parser
│   │   └── prepare_dataset.py      # Leakage-free group split, cropping, class weights
│   ├── models/
│   │   ├── detector.py             # Stage-1 OpenCV YuNet face detector
│   │   ├── architectures.py        # Custom CNN, MobileNetV2, EfficientNetB0
│   │   ├── classifier.py           # Stage-2 batched Keras classifier wrapper
│   │   ├── gradcam.py              # Grad-CAM heatmap & overlay generator
│   │   └── evaluation.py           # Hard-case simulators & model recommender
│   └── utils/
│       ├── pipeline.py             # End-to-end RAM-only image/video pipeline
│       └── reporting.py            # Anonymous CSV / JSON / Markdown report export
├── notebooks/
│   └── colab_train_evaluate.ipynb  # Complete Google Colab training & evaluation
├── models/
│   └── face_detector/              # YuNet ONNX weights + Colab-trained .keras files
├── artifacts/                      # Colab evaluation_summary.json & plots
├── tests/                          # Pytest suite (data split, detector, gradcam, pipeline, UI)
├── docs/
│   ├── project_report.md           # Academic project report & diagrams
│   ├── presentation_outline.md     # 12-slide presentation guide
│   └── viva_qa.md                  # 20 viva questions with detailed answers
└── requirements.txt
```

---

## Quick Start (Local Windows / macOS / Linux)

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If `tensorflow` is not installed yet locally and you only want CPU inference, `pip install tensorflow` works on Python 3.11.)*

### 2. Run Automated Tests
```powershell
python -m pytest -v
```

### 3. Train Models on Google Colab (GPU)
1. Zip the `src/` folder into `src.zip`.
2. Open [`notebooks/colab_train_evaluate.ipynb`](notebooks/colab_train_evaluate.ipynb) in **Google Colab** (Runtime → T4 GPU).
3. Run all cells top-to-bottom (upload `src.zip` and your Kaggle `kaggle.json` when prompted).
4. Download `colab_outputs.zip` from the final cell and extract it into `Facce_Mask_Detection/` so `models/*.keras` and `artifacts/*` are populated.

### 4. Launch the Streamlit Application
```powershell
python -m streamlit run app/streamlit_app.py
```
Open **http://localhost:8501** in your browser.

---

## Deployment Steps (Streamlit Community Cloud)
1. **Prepare Repository**: Ensure `models/face_detector/face_detection_yunet_2023mar.onnx`, your chosen deployment `.keras` file (e.g., `models/mobilenet_v2.keras` via Git LFS or direct commit if under 100 MB), and `artifacts/` are pushed to GitHub.
2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
   - Click **New app** → select your repository and branch.
   - Set **Main file path** to `app/streamlit_app.py`.
   - Click **Deploy**. Streamlit installs `requirements.txt` automatically.
3. **Webcam Note on Cloud**: Live WebRTC in cloud containers works over HTTPS automatically; if a corporate/campus firewall blocks WebRTC UDP ports, users can switch to the built-in **Snapshot Capture (Browser Camera)** tab.

---

## Dataset & License
- **Dataset**: [Face Mask Detection (`andrewmvd/face-mask-detection`)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) on Kaggle.
- **License**: **CC0: Public Domain**.
- **Detector**: OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, MIT License).
=======
# Face_mask_detection
Privacy-first, two-stage Face Mask Detection system (OpenCV YuNet + EfficientNetB0/MobileNetV2) classifying Mask, No Mask, and Incorrect Mask across images, videos, and live webcam with Grad-CAM explainability.
>>>>>>> 3a062f451cfd6fb728fc71b056a55bb4e231c65d
