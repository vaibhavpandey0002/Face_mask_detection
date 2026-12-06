"""Page 2: Detect — Image Upload, Video Upload & Consent-Gated Live Webcam."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st

from app.components.consent_gate import require_webcam_consent
from app.components.session_state import record_anonymous_run
from app.components.ui_theme import render_hero, render_status_badge
from src.config import (
    CLASS_NAMES,
    DEFAULT_CLASSIFICATION_CONFIDENCE,
    DEFAULT_DETECTION_CONFIDENCE,
    DISPLAY_LABELS,
    FACE_DETECTOR_DIR,
)
from src.models.classifier import MaskClassifier, discover_trained_models
from src.models.detector import FaceDetector
from src.utils.pipeline import FaceResult, MaskDetectionPipeline, empty_class_counts
from src.utils.reporting import (
    build_summary_dict,
    export_report_csv,
    export_report_json,
    export_report_markdown,
)


@st.cache_resource(show_spinner="Loading YuNet face detector...")
def _get_detector() -> FaceDetector:
    return FaceDetector(detector_dir=FACE_DETECTOR_DIR, auto_download=True)


@st.cache_resource(show_spinner="Loading classification model...")
def _get_classifier(model_path_str: str, model_label: str) -> MaskClassifier:
    return MaskClassifier(model_path=Path(model_path_str), model_name=model_label)


def _render_results_panel(
    counts: dict[str, int],
    faces: list[FaceResult],
    input_mode: str,
    model_label: str,
    cls_threshold: float,
    inference_ms: float,
    extra_meta: dict | None = None,
) -> None:
    """Render anonymous counts, accessible per-face badges, and download buttons."""
    total_faces = sum(counts.values())
    st.subheader("Detection Summary")

    m1, m2 = st.columns(2)
    m1.metric("Total Faces", total_faces)
    compliance = (100.0 * counts.get("with_mask", 0) / total_faces) if total_faces > 0 else 0.0
    m2.metric("Compliance", f"{compliance:.1f}%")

    # Class counts with color + text label
    st.markdown("**Anonymous Class Counts**")
    for cls_key in ["with_mask", "without_mask", "mask_weared_incorrect", "uncertain"]:
        label = DISPLAY_LABELS.get(cls_key, "UNCERTAIN")
        badge = render_status_badge(cls_key, label)
        st.markdown(f"{badge} &nbsp; **{counts.get(cls_key, 0)}**", unsafe_allow_html=True)

    st.caption(f"Processing time: {inference_ms:.1f} ms")

    if faces:
        st.markdown("---")
        st.markdown("**Per-Face Breakdown**")
        for face in faces:
            badge = render_status_badge(
                face.class_key,
                f"#{face.face_index} {face.display_label}",
                f" ({face.confidence * 100:.1f}%)",
            )
            st.markdown(badge, unsafe_allow_html=True)

    # Downloadable Anonymous Reports
    st.markdown("---")
    st.markdown("**Export Summary Report**")
    summary = build_summary_dict(
        input_mode=input_mode,
        model_name=model_label,
        confidence_threshold=cls_threshold,
        counts=counts,
        faces=faces,
        inference_ms=inference_ms,
        extra_meta=extra_meta,
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "CSV",
        data=export_report_csv(summary),
        file_name="mask_detection_report.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        "JSON",
        data=export_report_json(summary),
        file_name="mask_detection_report.json",
        mime="application/json",
        width="stretch",
    )
    d3.download_button(
        "MD",
        data=export_report_markdown(summary),
        file_name="mask_detection_report.md",
        mime="text/markdown",
        width="stretch",
    )


def _render_empty_preview(title: str, hint: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state-box">
            <h4>{title}</h4>
            <p>{hint}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(selected_model_label: Optional[str], selected_model_path: Optional[Path]) -> None:
    render_hero(
        "Detection Studio",
        "Run mask compliance checks on images, videos, or live webcam — strictly in RAM.",
    )

    if selected_model_path is None or not selected_model_path.is_file():
        st.error(
            "No trained `.keras` mask classification model was found in `models/`. "
            "Run `notebooks/colab_train_evaluate.ipynb` on Google Colab, download "
            "`colab_outputs.zip`, and extract `.keras` files into the `models/` folder."
        )
        return

    try:
        detector = _get_detector()
        classifier = _get_classifier(str(selected_model_path), selected_model_label or "Model")
        pipeline = MaskDetectionPipeline(detector=detector, classifier=classifier)
    except Exception as exc:
        st.error(f"Could not initialize inference pipeline: {exc}")
        return

    # Top control bar
    c_mode, c_cls, c_det, c_cam = st.columns([1.4, 1.2, 1.2, 1.0])
    with c_mode:
        input_mode = st.radio(
            "Input Mode",
            ["Image Upload", "Video Upload", "Live Webcam"],
            horizontal=True,
        )
    with c_cls:
        cls_threshold = st.slider(
            "Classification Confidence Threshold",
            min_value=0.30,
            max_value=0.95,
            value=DEFAULT_CLASSIFICATION_CONFIDENCE,
            step=0.05,
            help="Predictions below this confidence are labeled UNCERTAIN.",
        )
    with c_det:
        det_threshold = st.slider(
            "Face Detector Sensitivity",
            min_value=0.30,
            max_value=0.90,
            value=DEFAULT_DETECTION_CONFIDENCE,
            step=0.05,
        )
    with c_cam:
        st.write("")
        include_gradcam = st.checkbox(
            "Show Grad-CAM",
            value=False,
            disabled=(input_mode != "Image Upload"),
            help="Visualizes which facial pixels drove the classifier decision (Image mode).",
        )

    st.markdown("---")
    col_preview, col_results = st.columns([1.65, 1.0], gap="large")

    # ------------------------------------------------------------------
    # MODE 1: IMAGE UPLOAD
    # ------------------------------------------------------------------
    if input_mode == "Image Upload":
        with col_preview:
            uploaded_img = st.file_uploader(
                "Upload an image (PNG, JPG, JPEG, WEBP)",
                type=["png", "jpg", "jpeg", "webp"],
                key="image_uploader",
            )
            if uploaded_img is None:
                _render_empty_preview(
                    "No Image Uploaded Yet",
                    "Use the Browse files button right above to upload a single-person or group photo.",
                )
                with col_results:
                    _render_results_panel(
                        empty_class_counts(),
                        [],
                        "Image Upload",
                        selected_model_label or "Model",
                        cls_threshold,
                        0.0,
                    )
                return

            try:
                with st.spinner("Detecting faces and classifying mask compliance..."):
                    raw_bytes = uploaded_img.getvalue()
                    result = pipeline.process_image_bytes(
                        raw_bytes,
                        det_threshold=det_threshold,
                        cls_threshold=cls_threshold,
                        include_gradcam=include_gradcam,
                    )
            except ValueError as err:
                st.error(f"Invalid or corrupt image file: {err}")
                with col_results:
                    _render_results_panel(
                        empty_class_counts(),
                        [],
                        "Image Upload",
                        selected_model_label or "Model",
                        cls_threshold,
                        0.0,
                    )
                return
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                return

            annotated_rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption="Annotated Detection Preview", width="stretch")

            if result.no_face_found:
                st.warning(
                    "No face found in this image. Try better lighting, a front/three-quarter "
                    "angle, or lowering the Face Detector Sensitivity slider."
                )
            elif include_gradcam and any(f.gradcam_overlay_bgr is not None for f in result.faces):
                with st.expander("Grad-CAM Visual Explanations (What the CNN Looked At)", expanded=True):
                    g_cols = st.columns(min(4, len(result.faces)))
                    for idx, face in enumerate(result.faces):
                        if face.gradcam_overlay_bgr is not None:
                            g_rgb = cv2.cvtColor(face.gradcam_overlay_bgr, cv2.COLOR_BGR2RGB)
                            g_cols[idx % len(g_cols)].image(
                                g_rgb,
                                caption=f"#{face.face_index} {face.display_label}",
                                width="stretch",
                            )

        # Record anonymous counts once per unique upload + model + threshold signature
        run_sig = f"img:{uploaded_img.name}:{uploaded_img.size}:{selected_model_label}:{cls_threshold}:{det_threshold}"
        if st.session_state.get("last_recorded_sig") != run_sig and not result.no_face_found:
            record_anonymous_run("Image Upload", selected_model_label or "Model", result.counts)
            st.session_state["last_recorded_sig"] = run_sig

        with col_results:
            _render_results_panel(
                result.counts,
                result.faces,
                "Image Upload",
                selected_model_label or "Model",
                cls_threshold,
                result.inference_ms,
            )

    # ------------------------------------------------------------------
    # MODE 2: VIDEO UPLOAD
    # ------------------------------------------------------------------
    elif input_mode == "Video Upload":
        with col_preview:
            uploaded_vid = st.file_uploader(
                "Upload a short video clip (MP4, AVI, MOV, MKV)",
                type=["mp4", "avi", "mov", "mkv"],
                key="video_uploader",
            )
            if uploaded_vid is None:
                _render_empty_preview(
                    "No Video Uploaded Yet",
                    "Use the Browse files button right above to sample frames in RAM and count mask compliance.",
                )
                with col_results:
                    _render_results_panel(
                        empty_class_counts(),
                        [],
                        "Video Upload",
                        selected_model_label or "Model",
                        cls_threshold,
                        0.0,
                    )
                return

            try:
                with st.spinner("Sampling video frames in memory and running detection..."):
                    vid_res = pipeline.process_video_bytes(
                        uploaded_vid.getvalue(),
                        det_threshold=det_threshold,
                        cls_threshold=cls_threshold,
                        sample_every_n_frames=8,
                        max_sampled_frames=30,
                        max_previews=4,
                    )
            except ValueError as err:
                st.error(f"Could not process video: {err}")
                with col_results:
                    _render_results_panel(
                        empty_class_counts(),
                        [],
                        "Video Upload",
                        selected_model_label or "Model",
                        cls_threshold,
                        0.0,
                    )
                return
            except Exception as exc:
                st.error(f"Video processing error: {exc}")
                return

            if not vid_res.preview_frames_rgb:
                st.warning(
                    f"Sampled {vid_res.sampled_frames} frames, but no faces were detected. "
                    "Try lowering the Face Detector Sensitivity slider."
                )
            else:
                st.success(
                    f"Sampled {vid_res.sampled_frames} frames "
                    f"({vid_res.frames_with_faces} with faces)."
                )
                p_cols = st.columns(2)
                for idx, frame_rgb in enumerate(vid_res.preview_frames_rgb):
                    p_cols[idx % 2].image(
                        frame_rgb,
                        caption=f"Sampled Frame Preview #{idx + 1}",
                        width="stretch",
                    )

        run_sig = f"vid:{uploaded_vid.name}:{uploaded_vid.size}:{selected_model_label}:{cls_threshold}:{det_threshold}"
        if st.session_state.get("last_recorded_sig") != run_sig and vid_res.total_face_detections > 0:
            record_anonymous_run("Video Upload", selected_model_label or "Model", vid_res.counts)
            st.session_state["last_recorded_sig"] = run_sig

        with col_results:
            _render_results_panel(
                vid_res.counts,
                vid_res.last_frame_faces,
                "Video Upload",
                selected_model_label or "Model",
                cls_threshold,
                vid_res.processing_ms,
                extra_meta={
                    "sampled_frames": vid_res.sampled_frames,
                    "frames_with_faces": vid_res.frames_with_faces,
                },
            )

    # ------------------------------------------------------------------
    # MODE 3: LIVE WEBCAM (CONSENT-GATED)
    # ------------------------------------------------------------------
    else:
        with col_preview:
            if not require_webcam_consent():
                _render_empty_preview(
                    "Camera Locked Pending Consent",
                    "Review and accept the privacy notice above to enable live webcam or snapshot detection.",
                )
                with col_results:
                    _render_results_panel(
                        empty_class_counts(),
                        [],
                        "Live Webcam",
                        selected_model_label or "Model",
                        cls_threshold,
                        0.0,
                    )
                return

            cam_method = st.radio(
                "Camera Mode",
                ["Live Video Stream (WebRTC)", "Snapshot Capture (Browser Camera)"],
                horizontal=True,
            )

            if cam_method == "Snapshot Capture (Browser Camera)":
                snap = st.camera_input("Take a snapshot (processed strictly in RAM)")
                if snap is None:
                    st.info("Click 'Take Photo' above. If your browser blocked the camera, allow camera permissions in the address bar.")
                    with col_results:
                        _render_results_panel(
                            empty_class_counts(),
                            [],
                            "Webcam Snapshot",
                            selected_model_label or "Model",
                            cls_threshold,
                            0.0,
                        )
                else:
                    try:
                        snap_bytes = snap.getvalue()
                        with st.spinner("Analyzing camera snapshot..."):
                            res = pipeline.process_image_bytes(
                                snap_bytes,
                                det_threshold=det_threshold,
                                cls_threshold=cls_threshold,
                                include_gradcam=False,
                            )
                        st.image(
                            cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB),
                            caption="Webcam Snapshot Result",
                            width="stretch",
                        )
                        if res.no_face_found:
                            st.warning("No face detected in snapshot. Adjust lighting or move closer.")
                        else:
                            snap_hash = hashlib.md5(snap_bytes).hexdigest()
                            run_sig = f"snap:{snap_hash}:{selected_model_label}:{cls_threshold}:{det_threshold}"
                            if st.session_state.get("last_recorded_sig") != run_sig:
                                record_anonymous_run("Webcam Snapshot", selected_model_label or "Model", res.counts)
                                st.session_state["last_recorded_sig"] = run_sig
                        with col_results:
                            _render_results_panel(
                                res.counts,
                                res.faces,
                                "Webcam Snapshot",
                                selected_model_label or "Model",
                                cls_threshold,
                                res.inference_ms,
                            )
                    except Exception as exc:
                        st.error(f"Camera snapshot error: {exc}")
            else:
                try:
                    import av
                    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

                    class MaskVideoProcessor(VideoProcessorBase):
                        def __init__(self) -> None:
                            self.lock = threading.Lock()
                            self.det_threshold = det_threshold
                            self.cls_threshold = cls_threshold
                            self._local_detector = FaceDetector(
                                detector_dir=FACE_DETECTOR_DIR, auto_download=False
                            )
                            self._local_pipeline = MaskDetectionPipeline(
                                detector=self._local_detector, classifier=classifier
                            )
                            self.latest_stats = {
                                "counts": empty_class_counts(),
                                "faces": [],
                                "ms": 0.0,
                            }

                        def recv(self, frame):
                            img_bgr = frame.to_ndarray(format="bgr24")
                            res = self._local_pipeline.process_image_bgr(
                                img_bgr,
                                det_threshold=self.det_threshold,
                                cls_threshold=self.cls_threshold,
                                include_gradcam=False,
                            )
                            with self.lock:
                                self.latest_stats["counts"] = res.counts
                                self.latest_stats["faces"] = res.faces
                                self.latest_stats["ms"] = res.inference_ms
                            return av.VideoFrame.from_ndarray(res.annotated_bgr, format="bgr24")

                    ctx = webrtc_streamer(
                        key="mask-live-webrtc",
                        video_processor_factory=MaskVideoProcessor,
                        rtc_configuration={
                            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                        },
                        media_stream_constraints={"video": True, "audio": False},
                        async_processing=True,
                    )
                    if ctx.video_processor is not None:
                        ctx.video_processor.det_threshold = det_threshold
                        ctx.video_processor.cls_threshold = cls_threshold

                    st.caption(
                        "If live WebRTC is blocked by your browser or network firewall, "
                        "switch to 'Snapshot Capture (Browser Camera)' above."
                    )
                    with col_results:
                        if ctx.video_processor is not None:
                            with ctx.video_processor.lock:
                                cur_counts = dict(ctx.video_processor.latest_stats["counts"])
                                cur_faces = list(ctx.video_processor.latest_stats["faces"])
                                cur_ms = float(ctx.video_processor.latest_stats["ms"])
                        else:
                            cur_counts = empty_class_counts()
                            cur_faces = []
                            cur_ms = 0.0
                        _render_results_panel(
                            cur_counts,
                            cur_faces,
                            "Live Webcam (WebRTC)",
                            selected_model_label or "Model",
                            cls_threshold,
                            cur_ms,
                        )
                except ImportError:
                    st.error(
                        "Live WebRTC requires `streamlit-webrtc` and `av`. "
                        "Install them via `pip install streamlit-webrtc av`, or use Snapshot Capture above."
                    )
