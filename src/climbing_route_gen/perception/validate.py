"""Perception module validation: mAP metrics plus a visual/manual-check helper.

Per the plan, Phase 1 validation is "mAP, manual check" - this module covers
both: `compute_map` runs Ultralytics' own validation (mAP50, mAP50-95) against
a held-out val split, and `draw_detections` renders predicted boxes on a
photo so you can eyeball whether they look right.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from climbing_route_gen.perception.classes import Detection


def compute_map(weights: str | Path, data_yaml: str | Path) -> dict[str, float]:
    """Run Ultralytics validation and return the headline mAP metrics."""
    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml))
    return {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def draw_detections(
    image_path: str | Path,
    detections: list[Detection],
    output_path: str | Path,
    box_color: tuple[int, int, int] = (0, 255, 0),
) -> Path:
    """Draw bounding boxes + labels on a copy of the image for manual inspection."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), box_color, -1)
        cv2.putText(image, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return output_path


def detection_summary(detections: list[Detection]) -> dict[str, int]:
    """Count detections per class - a quick sanity check before deep validation."""
    counts: dict[str, int] = {}
    for det in detections:
        counts[det.class_name] = counts.get(det.class_name, 0) + 1
    return counts


def _dummy_canvas(width: int = 640, height: int = 480) -> np.ndarray:
    """Blank canvas used by tests/demos that don't need a real wall photo."""
    return np.full((height, width, 3), 220, dtype=np.uint8)
