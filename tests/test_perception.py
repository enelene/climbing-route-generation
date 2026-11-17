"""Tests for the parts of the perception module that don't require a trained
YOLO model or network access: dataset.yaml generation and the
detection/visualization helpers used for manual validation.
"""

import cv2
import yaml

from climbing_route_gen.perception.classes import TYPED_HOLD_CLASSES, Detection
from climbing_route_gen.perception.detect_holds import build_data_yaml
from climbing_route_gen.perception.validate import (
    _dummy_canvas,
    detection_summary,
    draw_detections,
)


def test_build_data_yaml_default_classes(tmp_path):
    yaml_path = build_data_yaml(tmp_path)

    config = yaml.safe_load(yaml_path.read_text())
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert config["names"] == {0: "hold", 1: "volume"}


def test_build_data_yaml_custom_classes(tmp_path):
    yaml_path = build_data_yaml(tmp_path, class_names=TYPED_HOLD_CLASSES)

    config = yaml.safe_load(yaml_path.read_text())
    assert config["names"][0] == "crimp"
    assert len(config["names"]) == len(TYPED_HOLD_CLASSES)


def test_detection_center_px():
    det = Detection(class_name="crimp", confidence=0.9, bbox_xyxy=(10, 10, 30, 50))
    assert det.center_px == (20.0, 30.0)


def test_detection_summary_counts_per_class():
    detections = [
        Detection("crimp", 0.9, (0, 0, 1, 1)),
        Detection("crimp", 0.8, (0, 0, 1, 1)),
        Detection("jug", 0.7, (0, 0, 1, 1)),
    ]
    assert detection_summary(detections) == {"crimp": 2, "jug": 1}


def test_draw_detections_writes_image(tmp_path):
    canvas = _dummy_canvas(200, 150)
    input_path = tmp_path / "input.png"
    cv2.imwrite(str(input_path), canvas)

    detections = [Detection("crimp", 0.95, (10, 10, 50, 50))]
    output_path = tmp_path / "out" / "annotated.png"

    result_path = draw_detections(input_path, detections, output_path)

    assert result_path.exists()
    annotated = cv2.imread(str(result_path))
    assert annotated.shape == canvas.shape
    # The drawn box should have changed at least some pixels vs. the blank canvas.
    assert not (annotated == canvas).all()
