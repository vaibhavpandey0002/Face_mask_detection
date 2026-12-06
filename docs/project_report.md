# Academic Project Report: Privacy-First Face Mask Detection System

---

## 1. Abstract
Public health compliance monitoring requires reliable, automated detection of face mask usage—distinguishing not only between **masked** and **unmasked** faces, but also **incorrectly worn masks** (e.g., exposed nose or chin). Traditional single-stage image classifiers struggle with multi-person scenes and background clutter, while legacy Haar Cascade face detectors frequently fail when masks occlude facial landmarks.

This project implements a **two-stage deep learning Face Mask Detection System** combining **OpenCV YuNet (ONNX CNN)** for robust occluded-face localization with fine-tuned Convolutional Neural Networks (**Custom CNN Baseline**, **MobileNetV2**, and **EfficientNetB0**) for 3-class classification (`MASK`, `NO MASK`, `INCORRECT MASK`). The dataset (`andrewmvd/face-mask-detection`, CC0) is audited for corruption and duplicates and split strictly by original `image_id` prior to cropping to eliminate data leakage. Class imbalance is addressed via balanced loss weighting, and explainability is provided through **Grad-CAM** heatmaps. Finally, the system is deployed as an accessible, privacy-first **Streamlit** web application supporting image upload, video upload, and consent-gated live webcam inference strictly in volatile RAM with zero identity tracking.

---

## 2. Problem Statement & Objectives
- **Problem**: Classify faces in real-world images, videos, and live streams into `with_mask`, `without_mask`, and `mask_weared_incorrect` under severe class imbalance, varying illumination, multi-face crowds, and side angles—without compromising individual privacy.
- **Objectives**:
  1. Audit and clean a 3-class public bounding-box dataset and eliminate train/test leakage.
  2. Compare a from-scratch Custom CNN against fine-tuned transfer-learning backbones (MobileNetV2 and EfficientNetB0).
  3. Evaluate per-class Precision, Recall, F1-score, Precision-Recall curves, latency, model size, Grad-CAM attention, and hard-case robustness.
  4. Deliver an accessible, privacy-preserving Streamlit interface with downloadable anonymous summary reports.

---

## 3. System Architecture & Data Flow Diagrams

### 3.1 System Architecture Diagram

```mermaid
flowchart LR
    subgraph UI["Streamlit Web UI (White & Dark Blue, Accessible)"]
        U1["Home & About/Privacy"]
        U2["Detect: Image / Video / Consent-Gated Webcam"]
        U3["Session-Only Dashboard & Model Performance"]
    end

    subgraph RAM["In-Memory Inference Pipeline (Zero Disk Persistence)"]
        D1["cv2.imdecode / PyAV BytesIO"]
        S1["Stage 1: OpenCV YuNet Face Detector (ONNX)"]
        P1["Crop Face w/ 8% Margin + Resize 224x224 RGB"]
        S2["Stage 2: Batched Keras Classifier"]
        G1["Optional Grad-CAM Overlay"]
        R1["Threshold Filter -> MASK / NO MASK / INCORRECT / UNCERTAIN"]
    end

    subgraph OUT["Anonymous Outputs"]
        O1["Labelled Bounding Box Preview"]
        O2["Anonymous Counts + CSV / JSON / MD Report"]
    end

    U2 --> D1 --> S1 --> P1 --> S2 --> R1
    P1 --> G1 --> O1
    R1 --> O1
    R1 --> O2
```

### 3.2 Training & Evaluation Data Flow Diagram (Google Colab)

```mermaid
flowchart TD
    A["Kaggle Dataset: andrewmvd/face-mask-detection (Images + VOC XML)"] --> B["Audit: Corrupt Check + MD5 Exact Dup + 64-bit dHash Near-Dup"]
    B --> C["Group Split by image_id (70% Train / 15% Val / 15% Test)"]
    C --> D["Crop Face BBoxes -> data/processed/{train,val,test}/{class}"]
    D --> E1["Train Set ONLY: Balanced Class Weights + Flip/Rotate/Zoom/Brightness/Blur"]
    D --> E2["Val & Test Sets: Clean Unaugmented Crops"]
    E1 --> F["Train 3 Models (Dropout, EarlyStopping, ReduceLROnPlateau, Checkpoints)"]
    E2 --> F
    F --> M1["Custom 4-Block CNN"]
    F --> M2["MobileNetV2 (Frozen -> Fine-Tune Top 30)"]
    F --> M3["EfficientNetB0 (Frozen -> Fine-Tune Top 30)"]
    M1 --> EV["Test Evaluation: Precision, Recall, Macro-F1, CM, PR Curves, Latency, Grad-CAM, Hard Cases"]
    M2 --> EV
    M3 --> EV
    EV --> EXP["Export models/*.keras + artifacts/evaluation_summary.json"]
```

---

## 4. Dataset Audit & Leakage-Free Preprocessing
- **Source**: Kaggle `andrewmvd/face-mask-detection` (**License**: CC0: Public Domain).
- **Integrity Checks (`src/data/eda_and_clean.py`)**:
  - Image verification via Pillow `Image.verify()` + OpenCV decoding.
  - Exact duplicate filtering via MD5 hash; near-duplicate flagging via 64-bit perceptual difference hash (`dHash`).
  - Bounding-box clamping and filtering of degenerate/tiny boxes (`< 16 px`).
- **Observed Dataset Counts**:
  - Total image files scanned: **853**
  - Valid annotated images: **848** (5 exact duplicate groups removed, 0 corrupt images, 0 missing/malformed XMLs, 11 near-duplicate pairs flagged)
  - Valid face crops (`>= 16 px`): **2,773** (1,248 ultra-tiny `< 16 px` crowd boxes skipped)
  - Face counts: `with_mask`: **2,261 (81.54%)**, `without_mask`: **418 (15.07%)**, `mask_weared_incorrect`: **94 (3.39%)** — imbalance ratio **24.05:1**
  - Leakage-free splits: **Train = 1,953** (`68 / 1,602 / 283`), **Val = 367** (`12 / 292 / 63`), **Test = 453** (`14 / 367 / 72`)
  - Smoothed balanced train class weights (`sqrt`): `{0: 3.0941, 1: 0.6375, 2: 1.5167}`
- **Anti-Leakage Strategy (`src/data/prepare_dataset.py`)**:
  - Multi-person crowd photos contain multiple faces sharing identical lighting and background. Splitting *after* cropping leaks the same photo across splits. We group by `image_id`, assign each image its rarest face class as the stratification label, split 70/15/15, assert disjoint `image_id` sets, and crop afterwards.
- **Training-Only Augmentation**: Horizontal flip, rotation (`±14.4°`), zoom (`±12%`), brightness (`±20%`), and 3×3 Gaussian blur (25% probability).

---

## 5. Model Design & Training Methodology
All models share a `[0, 255]` float32 RGB input contract (`224×224×3`) with internal `tf.keras.layers.Rescaling` layers (`src/models/architectures.py`) to guarantee zero preprocessing mismatch between training and deployment:
1. **Custom Baseline CNN**: 4 `Conv2D -> BatchNorm -> ReLU -> MaxPool` blocks (`32, 64, 128, 256`), `GlobalAveragePooling2D`, `Dropout(0.4/0.3)`, `Dense(128)`, 3-class `Softmax`.
2. **MobileNetV2**: Depthwise-separable inverted residual backbone pretrained on ImageNet. Stage 1 trains the head (`lr=1e-3`); Stage 2 unfreezes the top 30 layers (`lr=1e-5`) while keeping `BatchNormalization` frozen.
3. **EfficientNetB0**: Compound-scaled MBConv backbone with Squeeze-and-Excitation attention, trained with the identical two-stage schedule.
- **Imbalance & Regularization**: `compute_class_weight('balanced')` on train labels, `EarlyStopping(patience=5)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, and `ModelCheckpoint(save_best_only=True)`.

---

## 6. Evaluation & Results (Held-Out Test Split, n = 453 Faces)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Params | Size (MB) | Latency (ms/face) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN (Baseline) | **80.79%** | 0.4616 | 0.8003 | 115,059 | 1.40 | 788.24 |
| MobileNetV2 (Fine-Tuned) | **89.18%** | 0.6946 | 0.8875 | 2,422,339 | 22.60 | 1492.31 |
| EfficientNetB0 (Fine-Tuned) | **90.29%** | **0.7567** | **0.9086** | 4,213,926 | 29.47 | 1804.68 |

- **Per-Class Analysis (EfficientNetB0)**:
  - `MASK` (`n=367`): Precision **0.9881**, Recall **0.9074**, F1 **0.9460**
  - `NO MASK` (`n=72`): Precision **0.6800**, Recall **0.9444**, F1 **0.7907**
  - `INCORRECT MASK` (`n=14`): Precision **0.5000**, Recall **0.5714**, F1 **0.5333**
- **Selected Model & Justification**: **`efficientnet_b0`** is selected as the default deployment model because it achieves the highest **Macro-F1 (0.7567)** and **Accuracy (90.29%)**, catching **57.14%** of minority `INCORRECT MASK` cases and **94.44%** of `NO MASK` cases, while `mobilenet_v2` remains selectable in the sidebar as a lighter (`22.6 MB`) faster alternative.
- **Grad-CAM Findings**: Visualized in `artifacts/gradcam_examples.png`, confirming the classifier focuses on the nose bridge, mouth, and mask edges rather than background pixels.
- **Hard-Case Stress Test Findings (`artifacts/hard_cases_report.json`)**:
  - Natural test difficulty tags: `small_face`: **329**, `multi_person`: **325**, `low_light`: **36**, `side_or_narrow`: **32**
  - Synthetic low-light test accuracy: **83.44%**
  - Lower-face occlusion (`hand/scarf` proxy on unmasked faces) no-mask retention: **15.28%** (demonstrates why hands/scarves covering the nose & mouth can mimic masks and why the Confidence Threshold / `UNCERTAIN` state is essential).

---

## 7. Privacy, Ethics & UI/UX Engineering
- **Privacy**: Zero facial recognition embeddings, zero disk storage for uploads/frames/crops, explicit consent notice gate prior to camera activation, and strictly numeric anonymous reports.
- **Accessibility**: White & Dark Blue high-contrast theme; Green/Red/Amber/Slate indicators always paired with uppercase text labels (`MASK`, `NO MASK`, `INCORRECT MASK`, `UNCERTAIN`).

---

## 8. Conclusion & Future Scope
The two-stage YuNet + fine-tuned CNN pipeline achieves accurate, explainable, and privacy-preserving mask compliance monitoring. Future work includes expanding the `mask_weared_incorrect` dataset with additional diverse lighting/scarf hard cases, INT8 TFLite quantization for Raspberry Pi / Jetson edge deployment, and multi-camera RTSP stream aggregation.
