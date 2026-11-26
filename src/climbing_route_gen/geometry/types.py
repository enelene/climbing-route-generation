"""Shared data types that cross the perception -> geometry -> generation boundary.

This is the "common data schema (JSON)" the proposal calls for between the
perception and generation modules: a Hold carries both its pixel position
(for drawing results back onto the photo in Phase 3) and its metric position
(for the reach model and style cost functions in Phase 2).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from climbing_route_gen.perception.classes import Detection


@dataclass
class Hold:
    hold_id: int
    class_name: str
    confidence: float
    position_px: tuple[float, float]
    position_mm: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Hold:
        return cls(
            hold_id=data["hold_id"],
            class_name=data["class_name"],
            confidence=data["confidence"],
            position_px=tuple(data["position_px"]),
            position_mm=tuple(data["position_mm"]),
        )


def holds_from_detections(detections: list[Detection], pixels_to_mm_fn) -> list[Hold]:
    """Build Holds from detector output, projecting each center point to mm.

    `pixels_to_mm_fn` is typically `functools.partial(pixels_to_mm, homography=H)`
    from `climbing_route_gen.geometry.homography`, kept generic here so this
    module doesn't need to depend on a specific homography being computed yet.
    """
    positions_px = [d.center_px for d in detections]
    positions_mm = pixels_to_mm_fn(positions_px) if positions_px else []

    return [
        Hold(
            hold_id=i,
            class_name=det.class_name,
            confidence=det.confidence,
            position_px=tuple(pos_px),
            position_mm=tuple(float(v) for v in pos_mm),
        )
        for i, (det, pos_px, pos_mm) in enumerate(
            zip(detections, positions_px, positions_mm, strict=True)
        )
    ]


def save_holds(holds: list[Hold], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([h.to_dict() for h in holds], indent=2),
        encoding="utf-8",
    )


def load_holds(path: str | Path) -> list[Hold]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Hold.from_dict(item) for item in data]
