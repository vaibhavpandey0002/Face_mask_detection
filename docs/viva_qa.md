# 20 Viva Questions & Answers — Face Mask Detection System

---

### 1. Why did you use a two-stage pipeline (face detector + classifier) instead of classifying the whole image directly?
**Answer:** Real-world images often contain multiple people at different scales plus cluttered backgrounds. A whole-image classifier cannot assign separate labels to multiple people in one photo and wastes capacity learning background noise. Stage 1 (`FaceDetector` in `src/models/detector.py`) isolates each face crop first, so Stage 2 (`MaskClassifier`) focuses 100% on facial features around the nose, mouth, and chin.

### 2. Why did you choose OpenCV YuNet (`FaceDetectorYN`) instead of Haar Cascades?
**Answer:** Haar Cascades rely on handcrafted edge/contrast features around the nose, mouth, and eyes—when a mask covers the lower face, Haar Cascades frequently miss the face altogether and struggle with side angles. YuNet is a lightweight (~232 KB ONNX) CNN trained on WIDER FACE that handles occluded (masked), small crowd, and angled faces reliably across both OpenCV 4.8+ and 5.0+.

### 3. Why did you split the dataset by `image_id` before cropping faces?
**Answer:** Crowd images in `andrewmvd/face-mask-detection` contain multiple faces sharing identical lighting, camera sensor noise, and background. If we cropped first and split randomly, crops from the same photo would appear in both train and test sets—a classic form of **data leakage** that artificially inflates test accuracy. In `src/data/prepare_dataset.py`, we group by `image_id`, stratify by each image's rarest class, verify disjoint `image_id` sets with assertions, and crop afterward.

### 4. How did you verify there were no duplicate or corrupt images in the dataset?
**Answer:** In `src/data/eda_and_clean.py`, every image is verified with Pillow `Image.verify()` and decoded via OpenCV to catch truncated/corrupt files. We compute **MD5 hashes** to remove byte-identical duplicates and **64-bit dHash (difference hashes)** to flag near-duplicate images by Hamming distance.

### 5. Why is `mask_weared_incorrect` harder to classify, and how did you handle class imbalance?
**Answer:** In public datasets, `with_mask` is the majority class while `mask_weared_incorrect` is a small minority. Without intervention, a CNN achieves high raw accuracy simply by ignoring the minority class. We handled this in two ways: (1) computing balanced `class_weight` on the training split (`compute_balanced_class_weights`) so errors on minority classes carry higher loss penalty, and (2) evaluating with **Macro-F1** and **Precision-Recall curves** rather than relying solely on accuracy.

### 6. Why did you apply data augmentation only to the training set and never to validation/test sets?
**Answer:** Augmentation (horizontal flip, rotation, zoom, brightness, Gaussian blur) increases training diversity so the model generalizes better. Validation and test sets must represent unmodified real-world data so performance metrics remain an honest benchmark.

### 7. Why did you build a Custom CNN baseline before using MobileNetV2 and EfficientNetB0?
**Answer:** A baseline model establishes a clean reference point for accuracy, parameter count, and latency. Comparing our 4-block Custom CNN against MobileNetV2 and EfficientNetB0 proves quantitatively how much ImageNet transfer learning improves Macro-F1 and generalization on a ~4,000-crop dataset.

### 8. What makes MobileNetV2 fast enough for real-time webcam detection?
**Answer:** MobileNetV2 uses **depthwise separable convolutions** (splitting standard spatial+channel convolution into a lightweight depthwise filter plus a 1×1 pointwise projection) and **inverted residual linear bottlenecks**, cutting multiply-accumulate operations dramatically compared to standard convolutions.

### 9. How does EfficientNetB0 differ from MobileNetV2?
**Answer:** EfficientNetB0 uses **compound scaling** (jointly balancing network depth, width, and input resolution) combined with **MBConv blocks** and **Squeeze-and-Excitation** channel attention, which re-weights informative feature channels dynamically.

### 10. Why did you freeze `BatchNormalization` layers during Stage-2 fine-tuning?
**Answer:** When unfreezing the top 30 backbone layers at a small fine-tuning learning rate (`1e-5`), training with small mini-batches (e.g., 32) can overwrite ImageNet's well-calibrated running mean and variance inside `BatchNormalization` layers, causing sudden validation accuracy drops. Keeping `BatchNormalization` frozen while fine-tuning convolutional weights preserves feature stability (`unfreeze_top_layers_for_finetuning` in `src/models/architectures.py`).

### 11. Why did you put `Rescaling` layers inside the Keras models instead of normalizing in a separate script?
**Answer:** Custom CNN expects `[0, 1]`, MobileNetV2 expects `[-1, 1]`, and EfficientNetB0 expects `[0, 255]`. Putting built-in `tf.keras.layers.Rescaling` inside each model guarantees that every model receives the exact same `[0, 255]` RGB input during both Colab training and Streamlit inference, preventing silent preprocessing mismatches.

### 12. Why use `GlobalAveragePooling2D` instead of `Flatten()` before the Dense head?
**Answer:** `Flatten()` on a `7×7×1280` feature map produces `62,720` features, exploding the parameter count of the next `Dense` layer and causing severe overfitting on small datasets. `GlobalAveragePooling2D` averages each feature map to a single scalar (`1,280` features), acting as structural regularization and preserving spatial alignment for Grad-CAM.

### 13. Explain the purpose of the three Keras callbacks you used.
**Answer:**
- **`ModelCheckpoint`**: Saves only the weights achieving the lowest `val_loss`.
- **`EarlyStopping`**: Halts training if `val_loss` stops improving for 5 epochs and restores the best weights, preventing overfitting.
- **`ReduceLROnPlateau`**: Halves the learning rate after 2 stagnant epochs so optimization can settle into a finer minimum.

### 14. How does Grad-CAM work, and why is it important in your project?
**Answer:** Grad-CAM (`src/models/gradcam.py`) computes gradients of the predicted class score with respect to the last convolutional layer's feature maps, global-average-pools them into channel weights, and takes a ReLU-weighted sum to produce a spatial heatmap. It proves the model makes decisions based on the **nose, mouth, and mask borders** rather than background shortcuts.

### 15. Why are Precision-Recall (PR) curves better than ROC curves for this dataset?
**Answer:** Under class imbalance, ROC curves can look overly optimistic because True Negatives dominate the False Positive Rate denominator. Precision-Recall curves ignore True Negatives and directly show the trade-off between **Precision** (how reliable a predicted label is) and **Recall** (how many actual cases—like `NO MASK` or `INCORRECT MASK`—are caught).

### 16. In a hospital or campus safety setting, which matters more for `NO MASK`: Precision or Recall?
**Answer:** **Recall** on `NO MASK` and `INCORRECT MASK` is critical because missing an unmasked person (a False Negative) defeats the safety screening goal. However, if Precision drops too low, staff face false-alarm fatigue. Our **Confidence Threshold slider** lets operators tune that trade-off by routing borderline cases to `UNCERTAIN`.

### 17. What happens when a face's predicted probability falls below the Confidence Threshold?
**Answer:** In `MaskClassifier.predict_batch()`, instead of forcing a potentially wrong label, the prediction is marked `is_uncertain=True` and labeled **`UNCERTAIN`** (Slate badge) so the user knows the face needs closer inspection (e.g., due to low light or hand occlusion).

### 18. What hard cases did you test, and what are the system's real-world limitations?
**Answer:** We tested low light (`simulate_low_light`), lower-face hand/scarf occlusion (`simulate_lower_face_occlusion`), multi-person crowds, and narrow/side-angle faces (`classify_face_box_difficulty`). A known limitation is that a hand or thick scarf covering the nose and mouth looks visually similar to a cloth mask—another reason our `UNCERTAIN` threshold and Grad-CAM inspection are essential.

### 19. How does your system protect user privacy?
**Answer:** First, it performs **zero face recognition**—no identity embeddings or face matching exist anywhere. Second, all uploaded images, video frames (`PyAV BytesIO` / `cv2.imdecode`), and cropped faces are processed strictly in **RAM** and never written to persistent storage. Third, live webcam access stays locked behind an explicit **Consent Notice Gate** (`app/components/consent_gate.py`), and exported reports contain only anonymous counts.

### 20. How did you test the reliability of your codebase?
**Answer:** We built an automated `pytest` suite covering five layers (`tests/test_data_split.py`, `tests/test_detector.py`, `tests/test_gradcam.py`, `tests/test_pipeline.py`, and `tests/test_ui.py`), verifying zero `image_id` leakage, duplicate/corrupt filtering, YuNet detection and NMS, Grad-CAM/hard-case helpers, RAM-only pipeline + report exports, and headless Streamlit `AppTest` boot checks.
