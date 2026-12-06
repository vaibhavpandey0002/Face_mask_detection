"""
Local / Automated End-to-End Training & Evaluation Runner.

Trains all three models (Custom CNN Baseline, MobileNetV2 Transfer + Fine-Tune,
EfficientNetB0 Transfer + Fine-Tune) on the leakage-free cropped dataset,
evaluates them on the held-out test set, generates Grad-CAM overlays and
hard-case stress metrics, and exports .keras checkpoints + artifacts/.

Run:
    python -m src.train_local
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

from src.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DISPLAY_LABELS,
    IMAGE_SIZE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
)
from src.data.eda_and_clean import audit_dataset, format_audit_report
from src.data.prepare_dataset import (
    compute_balanced_class_weights,
    export_cropped_splits,
    split_annotations_leakage_free,
)
from src.models.architectures import (
    build_callbacks,
    build_custom_cnn,
    build_efficientnet_b0,
    build_keras_train_augmentation,
    build_mobilenet_v2,
    unfreeze_top_layers_for_finetuning,
)
from src.models.evaluation import (
    classify_face_box_difficulty,
    recommend_deployment_model,
    simulate_low_light,
    simulate_lower_face_occlusion,
)
from src.models.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_bgr

BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


def _plot_learning_curves(histories: List[tf.keras.callbacks.History], title: str, save_path: Path) -> None:
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc.extend(h.history.get("accuracy", []))
        val_acc.extend(h.history.get("val_accuracy", []))
        loss.extend(h.history.get("loss", []))
        val_loss.extend(h.history.get("val_loss", []))

    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, acc, label="Train Acc", lw=2)
    axes[0].plot(epochs, val_acc, label="Val Acc", lw=2)
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, loss, label="Train Loss", lw=2)
    axes[1].plot(epochs, val_loss, label="Val Loss", lw=2)
    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _load_split_dataset(split_name: str, shuffle: bool = False) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        PROCESSED_DATA_DIR / split_name,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=RANDOM_SEED,
    )


def run_training_and_evaluation() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Audit & create leakage-free cropped splits if not prepared yet
    print("Auditing raw dataset...")
    audit_report = audit_dataset(RAW_DATA_DIR, deduplicate_exact=True)
    print(format_audit_report(audit_report))

    splits = split_annotations_leakage_free(audit_report.valid_annotations)
    manifest_path = PROCESSED_DATA_DIR / "split_manifest.json"
    if not manifest_path.is_file():
        split_summary = export_cropped_splits(splits, PROCESSED_DATA_DIR, target_size=IMAGE_SIZE)
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            split_summary = json.load(f)["split_counts"]

    class_weights = compute_balanced_class_weights(splits["train"], damp_power=0.5)
    print("Split summary:", split_summary)
    print("Smoothed balanced train class weights (sqrt):", class_weights)

    # Save audit summary artifact too
    audit_json = {
        "total_images_found": audit_report.total_images_found,
        "valid_images": audit_report.valid_images,
        "corrupt_images": len(audit_report.corrupt_images),
        "missing_annotations": len(audit_report.missing_annotations),
        "malformed_annotations": len(audit_report.malformed_annotations),
        "exact_duplicate_groups": len(audit_report.exact_duplicate_groups),
        "near_duplicate_pairs": len(audit_report.near_duplicate_pairs),
        "invalid_boxes_skipped": audit_report.invalid_boxes_skipped,
        "unknown_labels_skipped": audit_report.unknown_labels_skipped,
        "class_counts": audit_report.class_counts,
        "imbalance_ratio": audit_report.imbalance_ratio,
        "class_weights": class_weights,
    }
    with open(ARTIFACTS_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2)

    # 2. Build tf.data pipelines (augmentation strictly on train_ds)
    raw_train_ds = _load_split_dataset("train", shuffle=True)
    val_ds = _load_split_dataset("val", shuffle=False).cache().prefetch(AUTOTUNE)
    test_ds = _load_split_dataset("test", shuffle=False).cache().prefetch(AUTOTUNE)

    apply_train_aug = build_keras_train_augmentation()
    train_ds = raw_train_ds.map(apply_train_aug, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    # 3A. Train Custom CNN Baseline
    print("\n=== Training Model 1: Custom CNN Baseline ===")
    custom_cnn = build_custom_cnn()
    custom_cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    custom_ckpt = MODELS_DIR / "custom_cnn.keras"
    h_custom = custom_cnn.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        class_weight=class_weights,
        callbacks=build_callbacks(custom_ckpt),
        verbose=2,
    )
    _plot_learning_curves([h_custom], "Custom CNN Baseline", ARTIFACTS_DIR / "history_custom_cnn.png")

    # 3B. Train MobileNetV2 (Stage 1 Frozen -> Stage 2 Fine-Tune)
    print("\n=== Training Model 2: MobileNetV2 (Transfer + Fine-Tune) ===")
    mobilenet_model, mobilenet_base = build_mobilenet_v2()
    mobilenet_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    mobilenet_ckpt = MODELS_DIR / "mobilenet_v2.keras"
    h_mn_s1 = mobilenet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=build_callbacks(mobilenet_ckpt),
        verbose=2,
    )
    mobilenet_model = unfreeze_top_layers_for_finetuning(
        mobilenet_model, mobilenet_base, num_layers_to_unfreeze=30, fine_tune_lr=1e-5
    )
    h_mn_s2 = mobilenet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weights,
        callbacks=build_callbacks(mobilenet_ckpt),
        verbose=2,
    )
    _plot_learning_curves(
        [h_mn_s1, h_mn_s2],
        "MobileNetV2 (Fine-Tuned)",
        ARTIFACTS_DIR / "history_mobilenet_v2.png",
    )

    # 3C. Train EfficientNetB0 (Stage 1 Frozen -> Stage 2 Fine-Tune)
    print("\n=== Training Model 3: EfficientNetB0 (Transfer + Fine-Tune) ===")
    effnet_model, effnet_base = build_efficientnet_b0()
    effnet_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    effnet_ckpt = MODELS_DIR / "efficientnet_b0.keras"
    h_eff_s1 = effnet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=build_callbacks(effnet_ckpt),
        verbose=2,
    )
    effnet_model = unfreeze_top_layers_for_finetuning(
        effnet_model, effnet_base, num_layers_to_unfreeze=30, fine_tune_lr=1e-5
    )
    h_eff_s2 = effnet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weights,
        callbacks=build_callbacks(effnet_ckpt),
        verbose=2,
    )
    _plot_learning_curves(
        [h_eff_s1, h_eff_s2],
        "EfficientNetB0 (Fine-Tuned)",
        ARTIFACTS_DIR / "history_efficientnet_b0.png",
    )

    # 4. Held-out Test Set Evaluation
    print("\n=== Evaluating All Models on Held-Out Test Split ===")
    y_true_oh = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_true = np.argmax(y_true_oh, axis=1)
    x_test_all = np.concatenate([x.numpy() for x, _ in test_ds], axis=0)

    display_order = [DISPLAY_LABELS[c] for c in CLASS_NAMES]
    model_specs = {
        "custom_cnn": ("Custom CNN (Baseline)", custom_ckpt),
        "mobilenet_v2": ("MobileNetV2 (Fine-Tuned)", mobilenet_ckpt),
        "efficientnet_b0": ("EfficientNetB0 (Fine-Tuned)", effnet_ckpt),
    }

    evaluation_summary: Dict[str, object] = {
        "dataset": "andrewmvd/face-mask-detection",
        "class_names": CLASS_NAMES,
        "split_counts": split_summary,
        "models": {},
    }

    for key, (label, ckpt_path) in model_specs.items():
        model = tf.keras.models.load_model(ckpt_path, compile=False)
        y_prob = model.predict(x_test_all, batch_size=32, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)

        sample = tf.convert_to_tensor(x_test_all[:1])
        infer_fn = tf.function(lambda x: model(x, training=False))
        _ = infer_fn(sample)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = infer_fn(sample)
        latency_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0

        report_dict = classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred)

        # Confusion Matrix Plot
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(display_order, rotation=20, ha="right")
        ax.set_yticklabels(display_order)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{label} — Confusion Matrix")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / f"cm_{key}.png", dpi=150)
        plt.close(fig)

        # One-vs-Rest Precision-Recall Curves
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for idx, cls_name in enumerate(CLASS_NAMES):
            prec, rec, _ = precision_recall_curve(y_true_oh[:, idx], y_prob[:, idx])
            ap = average_precision_score(y_true_oh[:, idx], y_prob[:, idx])
            ax.plot(rec, prec, lw=2, label=f"{DISPLAY_LABELS[cls_name]} (AP={ap:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{label} — Precision-Recall Curves")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / f"pr_{key}.png", dpi=150)
        plt.close(fig)

        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        evaluation_summary["models"][key] = {
            "label": label,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
            "per_class": {c: report_dict[c] for c in CLASS_NAMES},
            "confusion_matrix": cm.tolist(),
            "params": int(model.count_params()),
            "size_mb": round(size_mb, 2),
            "latency_ms_per_face": round(latency_ms, 2),
        }
        print(f"\n--- {label} ---")
        print(classification_report(y_true, y_pred, target_names=display_order, digits=4, zero_division=0))

    best_key = recommend_deployment_model(evaluation_summary)
    evaluation_summary["recommended_model"] = best_key
    with open(ARTIFACTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)
    print(f"Saved evaluation_summary.json | Recommended model: {best_key}")

    # 5. Grad-CAM & Hard-Case Stress Evaluation on Recommended Model
    best_model = tf.keras.models.load_model(model_specs[best_key][1], compile=False)

    selected_indices: List[int] = []
    for cls_idx in range(len(CLASS_NAMES)):
        matches = np.where(y_true == cls_idx)[0][:2]
        selected_indices.extend(matches.tolist())

    fig, axes = plt.subplots(len(selected_indices), 2, figsize=(7, 2.8 * len(selected_indices)))
    for row_i, sample_idx in enumerate(selected_indices):
        rgb_img = x_test_all[sample_idx].astype(np.uint8)
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        heatmap, pred_idx, conf = compute_gradcam_heatmap(
            best_model, x_test_all[sample_idx : sample_idx + 1]
        )
        overlay_bgr = overlay_gradcam_on_bgr(bgr_img, heatmap, alpha=0.45)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        true_lbl = DISPLAY_LABELS[CLASS_NAMES[int(y_true[sample_idx])]]
        pred_lbl = DISPLAY_LABELS[CLASS_NAMES[pred_idx]]
        axes[row_i, 0].imshow(rgb_img)
        axes[row_i, 0].set_title(f"Actual: {true_lbl}")
        axes[row_i, 0].axis("off")
        axes[row_i, 1].imshow(overlay_rgb)
        axes[row_i, 1].set_title(f"Grad-CAM -> {pred_lbl} ({conf*100:.1f}%)")
        axes[row_i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "gradcam_examples.png", dpi=150)
    plt.close(fig)

    # Hard-case synthetic stress tests
    x_low_light = np.array(
        [
            cv2.cvtColor(
                simulate_low_light(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)),
                cv2.COLOR_BGR2RGB,
            )
            for img in x_test_all
        ],
        dtype=np.float32,
    )
    low_light_acc = float(
        accuracy_score(y_true, np.argmax(best_model.predict(x_low_light, batch_size=32, verbose=0), axis=1))
    )

    no_mask_idx = CLASS_NAMES.index("without_mask")
    no_mask_mask = y_true == no_mask_idx
    x_occluded = np.array(
        [
            cv2.cvtColor(
                simulate_lower_face_occlusion(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)),
                cv2.COLOR_BGR2RGB,
            )
            for img in x_test_all[no_mask_mask]
        ],
        dtype=np.float32,
    )
    occ_preds = np.argmax(best_model.predict(x_occluded, batch_size=32, verbose=0), axis=1)
    occ_retention = float(np.mean(occ_preds == no_mask_idx))

    by_img = defaultdict(list)
    for ann in splits["test"]:
        by_img[ann.image_id].append(ann)
    tag_counts: Dict[str, int] = defaultdict(int)
    for anns in by_img.values():
        img_bgr = cv2.imread(str(anns[0].image_path))
        if img_bgr is None:
            continue
        for a in anns:
            for t in classify_face_box_difficulty(img_bgr, len(anns), a.xmax - a.xmin, a.ymax - a.ymin):
                tag_counts[t] += 1

    hard_cases_report = {
        "evaluated_model": best_key,
        "synthetic_low_light_accuracy": round(low_light_acc, 4),
        "synthetic_occlusion_no_mask_retention": round(occ_retention, 4),
        "natural_test_hard_case_counts": dict(tag_counts),
    }
    with open(ARTIFACTS_DIR / "hard_cases_report.json", "w", encoding="utf-8") as f:
        json.dump(hard_cases_report, f, indent=2)
    print("Hard-case report:", hard_cases_report)


if __name__ == "__main__":
    run_training_and_evaluation()
