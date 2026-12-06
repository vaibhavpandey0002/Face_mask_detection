# Presentation Outline — Face Mask Detection System (12 Slides)

## Slide 1: Title Slide
- **Title**: Privacy-First Face Mask Detection System Using Two-Stage Deep Learning
- **Subtitle**: Student Name | Roll No | Department | Guide Name
- **Visual**: Clean hero screenshot of the Streamlit `Home` page.

## Slide 2: Motivation & Problem Statement
- Why simple binary (Mask / No Mask) detectors are insufficient in real settings: incorrectly worn masks (nose exposed / chin strap) carry transmission risk.
- Key engineering challenges: multi-person scenes, severe class imbalance, occluded facial features, and privacy concerns around facial surveillance.

## Slide 3: Dataset & Anti-Leakage Data Pipeline
- **Source**: Kaggle `andrewmvd/face-mask-detection` (CC0: Public Domain, 3 classes + PASCAL VOC bounding boxes).
- **Quality Audit**: Corrupt image verification + MD5 exact & 64-bit dHash near-duplicate checks (`src/data/eda_and_clean.py`).
- **Key Insight**: Group splitting by `image_id` (70/15/15) *before* cropping prevents crowd-photo data leakage (`src/data/prepare_dataset.py`).

## Slide 4: Handling Class Imbalance & Augmentation
- Real distribution breakdown: `with_mask`: **2,261 (81.54%)**, `without_mask`: **418 (15.07%)**, `mask_weared_incorrect`: **94 (3.39%)** across 848 deduplicated images (**24.05:1** imbalance).
- **Two safeguards**:
  1. Balanced `class_weight` computed strictly on the training split.
  2. Training-only augmentations: horizontal flip, rotation, zoom, brightness, Gaussian blur.

## Slide 5: Two-Stage System Architecture
- **Why Two Stages?** Whole-image classifiers fail on crowds; Haar Cascades fail on masked faces.
- **Stage 1**: OpenCV YuNet ONNX CNN (~232 KB) detects masked, small, and angled faces.
- **Stage 2**: Batched 224×224 RGB CNN classifies each crop.
- **Visual**: System Architecture Diagram from `docs/project_report.md`.

## Slide 6: Model Comparison & Fine-Tuning Strategy
- **Baseline**: Custom 4-Block CNN (`GlobalAveragePooling2D` + `Dropout` + `BatchNorm`).
- **Transfer Learning**: MobileNetV2 & EfficientNetB0 (ImageNet weights → frozen head @ `1e-3` → unfreeze top 30 layers @ `1e-5` with frozen `BatchNormalization`).
- **Training Controls**: `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`.

## Slide 7: Quantitative Results (Held-Out Test Split)
- **Table**: Custom CNN (**80.79%** acc / **0.4616** Macro-F1 / 1.40 MB) vs MobileNetV2 (**89.18%** acc / **0.6946** Macro-F1 / 22.60 MB) vs EfficientNetB0 (**90.29%** acc / **0.7567** Macro-F1 / 29.47 MB).
- Highlight why **Macro-F1** matters more than raw accuracy under class imbalance.

## Slide 8: Confusion Matrix & Precision-Recall Curves
- **Visuals**: Side-by-side `cm_<best>.png` and `pr_<best>.png` from `artifacts/`.
- Discuss per-class Precision/Recall trade-offs, especially for `INCORRECT MASK`.

## Slide 9: Explainability (Grad-CAM) & Hard-Case Stress Testing
- **Visual**: `artifacts/gradcam_examples.png` proving attention focuses on the nose, mouth, and mask borders.
- **Stress Tests**: Low light, side/narrow faces, multi-person crowds, and lower-face occlusion (hands/scarves proxy).

## Slide 10: UI/UX Design & Live Application Demo
- White & Dark Blue accessible design; color + text badges (`MASK`, `NO MASK`, `INCORRECT MASK`, `UNCERTAIN`).
- Walk through the 5 pages: `Home`, `Detect` (Image / Video / Webcam + Confidence Slider + CSV/JSON/MD Export), `Dashboard`, `Model Performance`, `About & Privacy`.

## Slide 11: Privacy-by-Design & Ethical AI
- Zero face recognition or identity tracking.
- Strictly RAM-only decoding (`cv2.imdecode` / `PyAV BytesIO`) — nothing written to disk.
- Explicit Consent Notice gate before camera activation.

## Slide 12: Conclusion, Limitations & Future Work
- Summary of achievements + 17 automated `pytest` checks.
- Limitations (extreme occlusion/scarf ambiguity) & future scope (TFLite INT8 edge quantization, larger `incorrect_mask` collection).
