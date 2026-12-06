"""
Anonymous Summary Report Generator (JSON, CSV, Markdown).

Privacy rule: reports contain ONLY aggregate class counts, per-face anonymous
index (#1, #2...), predicted label, confidence scores, and timestamps — never
image pixels, file paths, or identity metadata.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from src.config import CLASS_NAMES, DISPLAY_LABELS
from src.utils.pipeline import FaceResult


def build_summary_dict(
    input_mode: str,
    model_name: str,
    confidence_threshold: float,
    counts: Dict[str, int],
    faces: List[FaceResult],
    inference_ms: float,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assemble a clean, privacy-safe summary dictionary for export."""
    total_faces = sum(counts.values())
    mask_count = counts.get("with_mask", 0)
    compliance_pct = round((100.0 * mask_count / total_faces), 2) if total_faces > 0 else 0.0

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_notice": "Anonymous summary only. No images, frames, crops, or identities stored.",
        "input_mode": input_mode,
        "model_name": model_name,
        "confidence_threshold": round(float(confidence_threshold), 2),
        "inference_ms": round(float(inference_ms), 2),
        "total_faces_counted": total_faces,
        "mask_compliance_percent": compliance_pct,
        "anonymous_counts": {
            DISPLAY_LABELS[c]: counts.get(c, 0) for c in CLASS_NAMES
        } | {"UNCERTAIN": counts.get("uncertain", 0)},
        "anonymous_face_breakdown": [
            {
                "face_number": f.face_index,
                "label": f.display_label,
                "confidence": round(f.confidence, 4),
                "detector_confidence": round(f.detector_confidence, 4),
            }
            for f in faces
        ],
    }
    if extra_meta:
        summary["session_meta"] = extra_meta
    return summary


def export_report_json(summary: Dict[str, Any]) -> str:
    """Serialize summary dictionary as formatted JSON."""
    return json.dumps(summary, indent=2)


def export_report_csv(summary: Dict[str, Any]) -> str:
    """Serialize summary counts + anonymous face breakdown into CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["Section", "Metric", "Value"])
    writer.writerow(["Metadata", "Generated UTC", summary["generated_at_utc"]])
    writer.writerow(["Metadata", "Input Mode", summary["input_mode"]])
    writer.writerow(["Metadata", "Model", summary["model_name"]])
    writer.writerow(["Metadata", "Confidence Threshold", summary["confidence_threshold"]])
    writer.writerow(["Summary", "Total Faces Counted", summary["total_faces_counted"]])
    writer.writerow(["Summary", "Mask Compliance (%)", summary["mask_compliance_percent"]])

    for label, count in summary["anonymous_counts"].items():
        writer.writerow(["Counts", label, count])

    if summary["anonymous_face_breakdown"]:
        writer.writerow([])
        writer.writerow(["Face #", "Label", "Classification Confidence", "Detector Confidence"])
        for row in summary["anonymous_face_breakdown"]:
            writer.writerow([
                row["face_number"],
                row["label"],
                row["confidence"],
                row["detector_confidence"],
            ])

    return buffer.getvalue()


def export_report_markdown(summary: Dict[str, Any]) -> str:
    """Render a clean Markdown report suitable for documentation or download."""
    lines = [
        "# Face Mask Detection — Anonymous Summary Report",
        "",
        f"- **Generated (UTC)**: {summary['generated_at_utc']}",
        f"- **Input Mode**: {summary['input_mode']}",
        f"- **Model**: {summary['model_name']}",
        f"- **Confidence Threshold**: {summary['confidence_threshold']}",
        f"- **Total Faces Counted**: {summary['total_faces_counted']}",
        f"- **Mask Compliance Rate**: {summary['mask_compliance_percent']}%",
        "",
        "## Anonymous Class Counts",
        "",
        "| Status | Count |",
        "| --- | ---: |",
    ]
    for label, count in summary["anonymous_counts"].items():
        lines.append(f"| {label} | {count} |")

    if summary["anonymous_face_breakdown"]:
        lines.extend([
            "",
            "## Per-Face Breakdown (Anonymous)",
            "",
            "| Face # | Status | Confidence | Detector Conf |",
            "| ---: | --- | ---: | ---: |",
        ])
        for row in summary["anonymous_face_breakdown"]:
            lines.append(
                f"| #{row['face_number']} | {row['label']} | "
                f"{row['confidence']*100:.1f}% | {row['detector_confidence']*100:.1f}% |"
            )

    lines.extend(["", f"> {summary['privacy_notice']}"])
    return "\n".join(lines)
