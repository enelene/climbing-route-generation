"""ArUco-based planar homography: pixel coordinates -> real-world millimeters.

The wall is assumed flat (see project scope). A single ArUco marker of known
real size, taped flat on the wall, gives us 4 point correspondences
(marker corners in pixels <-> marker corners in real mm), which is enough to
solve for the homography that maps ANY pixel on the same wall plane to real
mm coordinates - not just the marker itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ArucoDetection:
    marker_id: int
    corners_px: np.ndarray  # shape (4, 2), order: top-left, top-right, bottom-right, bottom-left


def detect_markers(image: np.ndarray, dictionary_name: str = "DICT_4X4_50") -> list[ArucoDetection]:
    """Detect all ArUco markers of the given dictionary in an image."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    corners, ids, _rejected = detector.detectMarkers(image)
    if ids is None:
        return []

    return [
        ArucoDetection(
            marker_id=int(np.asarray(marker_id).reshape(-1)[0]), corners_px=corner.reshape(4, 2)
        )
        for corner, marker_id in zip(corners, ids, strict=True)
    ]


def load_marker_real_side_mm(meta_path: Path) -> float:
    """Read a marker's real printed side length from its metadata JSON.

    Prefers 'measured_side_mm' (the ground truth, filled in by hand with a
    ruler after printing) and falls back to 'intended_side_mm' with a warning,
    since the intended size is only a target, not a guarantee.
    """
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    measured = meta.get("measured_side_mm")
    if measured is not None:
        return float(measured)

    intended = meta.get("intended_side_mm")
    if intended is None:
        raise ValueError(f"{meta_path} has neither measured_side_mm nor intended_side_mm set")
    print(
        f"WARNING: {meta_path} has no measured_side_mm yet - using the unverified "
        f"intended_side_mm={intended}. Measure the printed marker and fill it in "
        "for accurate real-world distances."
    )
    return float(intended)


def marker_corners_real_mm(side_mm: float) -> np.ndarray:
    """Real-world (mm) coordinates of a marker's 4 corners in its own local frame.

    Order matches cv2.aruco's corner order: top-left, top-right, bottom-right,
    bottom-left, with the origin at the marker's top-left corner.
    """
    return np.array(
        [
            [0.0, 0.0],
            [side_mm, 0.0],
            [side_mm, side_mm],
            [0.0, side_mm],
        ],
        dtype=np.float32,
    )


def compute_wall_homography(detection: ArucoDetection, side_mm: float) -> np.ndarray:
    """Homography H mapping pixel coords on the wall plane -> real-world mm.

    Valid only for points that lie on the same physical plane as the marker
    (i.e. the flat wall), since a single homography can't model depth.
    """
    src_px = detection.corners_px.astype(np.float32)
    dst_mm = marker_corners_real_mm(side_mm)
    homography, _status = cv2.findHomography(src_px, dst_mm, method=0)
    if homography is None:
        raise RuntimeError("Failed to compute homography from marker corners")
    return homography


def pixels_to_mm(points_px: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Apply a homography to an array of pixel points, returning mm coordinates.

    points_px: shape (N, 2). Returns: shape (N, 2).
    """
    points_px = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    points_mm = cv2.perspectiveTransform(points_px, homography)
    return points_mm.reshape(-1, 2)


def distance_mm(
    point_a_px: tuple[float, float], point_b_px: tuple[float, float], homography: np.ndarray
) -> float:
    """Real-world distance in mm between two pixel points on the wall plane."""
    a_mm, b_mm = pixels_to_mm(np.array([point_a_px, point_b_px]), homography)
    return float(np.linalg.norm(a_mm - b_mm))
