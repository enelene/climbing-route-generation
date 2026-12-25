"""Hold-type classification: crop-then-classify, not detect-on-the-whole-photo.

The `hold-classification` dataset (capstone-kz2o9) is one hold per image,
roughly centered, no clutter - that's what the type classifier was trained
on. Running it directly on a full multi-hold wall photo doesn't match that
training distribution at all (it would try to find "the one dominant hold"
in a photo that has dozens). The correct two-stage pipeline from the
proposal is:

    1. Run the hold/volume detector on the full wall photo -> many boxes.
    2. For each detected hold, crop it out (with a little padding) and run
       the type classifier on JUST that crop -> one type per hold.

`classify_holds` below does exactly that.
"""

from __future__ import annotations

import cv2
import numpy as np

from climbing_route_gen.perception.classes import Detection
from climbing_route_gen.perception.detect_holds import load_model


def crop_with_padding(
    image: np.ndarray, bbox_xyxy: tuple[float, float, float, float], pad_frac: float = 0.15
) -> np.ndarray:
    """Crop a bbox region out of an image with a small margin, clipped to image bounds."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad_x = (x2 - x1) * pad_frac
    pad_y = (y2 - y1) * pad_frac

    x1c = max(0, int(x1 - pad_x))
    y1c = max(0, int(y1 - pad_y))
    x2c = min(width, int(x2 + pad_x))
    y2c = min(height, int(y2 + pad_y))

    return image[y1c:y2c, x1c:x2c]


def classify_holds(
    image_path: str,
    hold_detections: list[Detection],
    classifier_weights: str,
    conf: float = 0.25,
    pad_frac: float = 0.15,
) -> list[Detection]:
    """Classify each detected hold's type by cropping it and running the type classifier.

    `hold_detections` should be detections from the hold/volume detector,
    already filtered down to holds (not volumes - the type classifier wasn't
    trained on volumes and has no class for them).

    Returns a new list of Detections with `class_name` replaced by the
    predicted type (e.g. "crimp"), keeping the original bbox. A hold whose
    crop produces no classifier prediction falls back to its original
    detection unchanged (still labeled with whatever class_name it came in
    with, e.g. "0") - that's a visible signal something needs a closer look,
    not a silent failure.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    model = load_model(str(classifier_weights))

    typed_detections = []
    for det in hold_detections:
        crop = crop_with_padding(image, det.bbox_xyxy, pad_frac)
        if crop.size == 0:
            typed_detections.append(det)
            continue

        results = model.predict(source=crop, conf=conf, verbose=False)
        boxes = results[0].boxes
        if len(boxes) == 0:
            typed_detections.append(det)
            continue

        best_idx = int(boxes.conf.argmax())
        class_id = int(boxes.cls[best_idx].item())
        type_confidence = float(boxes.conf[best_idx].item())

        typed_detections.append(
            Detection(
                class_name=results[0].names[class_id],
                confidence=det.confidence * type_confidence,
                bbox_xyxy=det.bbox_xyxy,
            )
        )

    return typed_detections
