"""Tests for ArUco detection + planar homography, using a synthetic perspective warp.

We take the real generated marker PNG, paste it into a larger canvas with a
known perspective distortion applied, then check that detect -> homography ->
pixels_to_mm recovers the correct real-world marker size and distances,
despite the warp. This validates the actual geometry math without needing a
real wall photo.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from climbing_route_gen.geometry.homography import (
    compute_wall_homography,
    detect_markers,
    distance_mm,
    load_marker_real_side_mm,
    marker_corners_real_mm,
    pixels_to_mm,
)

MARKER_PNG = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "aruco_marker" / "marker_0.png"
)
MARKER_META = MARKER_PNG.with_name("marker_0_meta.json")

pytestmark = pytest.mark.skipif(
    not MARKER_PNG.exists(), reason="run scripts/generate_aruco_marker.py first"
)

KNOWN_SIDE_MM = 150.0  # matches the fixture's intended_side_mm


def _warped_scene(skew_px: float = 80.0, canvas_size: int = 1000) -> np.ndarray:
    """Paste the marker into a canvas, then apply a known perspective warp."""
    marker = cv2.imread(str(MARKER_PNG), cv2.IMREAD_GRAYSCALE)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    marker = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    canvas = np.full((canvas_size, canvas_size, 3), 200, dtype=np.uint8)
    mh, mw = marker.shape[:2]
    offset = (canvas_size - mw) // 2
    canvas[offset : offset + mh, offset : offset + mw] = marker

    src = np.float32([[0, 0], [canvas_size, 0], [canvas_size, canvas_size], [0, canvas_size]])
    dst = np.float32(
        [
            [skew_px, 0],
            [canvas_size - skew_px / 2, skew_px / 3],
            [canvas_size, canvas_size],
            [0, canvas_size],
        ]
    )
    perspective = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        canvas, perspective, (canvas_size, canvas_size), borderValue=(200, 200, 200)
    )


def test_detect_markers_finds_the_marker():
    scene = _warped_scene()
    detections = detect_markers(scene)
    assert len(detections) == 1
    assert detections[0].marker_id == 0
    assert detections[0].corners_px.shape == (4, 2)


def test_homography_recovers_marker_side_length():
    scene = _warped_scene()
    [detection] = detect_markers(scene)

    homography = compute_wall_homography(detection, side_mm=KNOWN_SIDE_MM)
    corners_mm = pixels_to_mm(detection.corners_px, homography)

    # Adjacent corner distances should all be close to the real side length.
    for i in range(4):
        side = np.linalg.norm(corners_mm[i] - corners_mm[(i + 1) % 4])
        assert side == pytest.approx(KNOWN_SIDE_MM, abs=1.0)


def test_distance_mm_between_two_points():
    scene = _warped_scene()
    [detection] = detect_markers(scene)
    homography = compute_wall_homography(detection, side_mm=KNOWN_SIDE_MM)

    # Opposite corners of the (square) marker are a diagonal apart.
    top_left, _top_right, bottom_right, _bottom_left = detection.corners_px
    diagonal = distance_mm(tuple(top_left), tuple(bottom_right), homography)
    expected_diagonal = KNOWN_SIDE_MM * (2**0.5)
    assert diagonal == pytest.approx(expected_diagonal, abs=1.5)


def test_marker_corners_real_mm_is_a_square():
    corners = marker_corners_real_mm(100.0)
    assert corners.shape == (4, 2)
    assert corners[0].tolist() == [0.0, 0.0]
    assert corners[2].tolist() == [100.0, 100.0]


def test_load_marker_real_side_mm_falls_back_to_intended(tmp_path):
    import json

    meta_path = tmp_path / "marker_meta.json"
    meta_path.write_text(json.dumps({"intended_side_mm": 150.0, "measured_side_mm": None}))

    side_mm = load_marker_real_side_mm(meta_path)
    assert side_mm == 150.0


def test_load_marker_real_side_mm_prefers_measured(tmp_path):
    import json

    meta_path = tmp_path / "marker_meta.json"
    meta_path.write_text(json.dumps({"intended_side_mm": 150.0, "measured_side_mm": 148.5}))

    side_mm = load_marker_real_side_mm(meta_path)
    assert side_mm == 148.5
