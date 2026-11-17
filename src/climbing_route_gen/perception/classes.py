"""Class taxonomies shared by hold/volume detection and hold-type classification."""

from __future__ import annotations

from dataclasses import dataclass

# Stage 1 (Elene, detection): just tell holds from volumes, no type yet.
GENERIC_CLASSES = ["hold", "volume"]

# Stage 2 (Ana, classification): hold type taxonomy from the proposal.
TYPED_HOLD_CLASSES = ["crimp", "jug", "pinch", "sloper", "pocket"]

# Combined class list, useful if type classification is trained as a single
# YOLO model (one pass) rather than detect-then-classify (two passes).
COMBINED_CLASSES = [*TYPED_HOLD_CLASSES, "volume"]


@dataclass
class Detection:
    """A single detected hold or volume, in pixel coordinates."""

    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels

    @property
    def center_px(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)
