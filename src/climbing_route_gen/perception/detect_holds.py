"""Hold & volume detection: fine-tuning and inference on top of a pretrained YOLO model.

Per the proposal, we reuse and fine-tune an existing detector rather than
training from scratch. Typical flow:

    1. Arrange your labeled dataset in the standard Ultralytics layout:
           <dataset_dir>/images/train, images/val
           <dataset_dir>/labels/train, labels/val
    2. python -m climbing_route_gen.perception.detect_holds build-yaml <dataset_dir>
    3. python -m climbing_route_gen.perception.detect_holds train <dataset_dir>/data.yaml
    4. python -m climbing_route_gen.perception.detect_holds predict <weights.pt> <image.jpg>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

from climbing_route_gen.perception.classes import GENERIC_CLASSES, Detection


def build_data_yaml(
    dataset_dir: Path, class_names: list[str] | None = None, yaml_path: Path | None = None
) -> Path:
    """Write an Ultralytics-format data.yaml describing the dataset layout and classes."""
    dataset_dir = Path(dataset_dir).resolve()
    class_names = class_names or GENERIC_CLASSES
    yaml_path = yaml_path or dataset_dir / "data.yaml"

    config = {
        "path": str(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return yaml_path


def load_model(weights: str = "yolov8n.pt") -> YOLO:
    """Load a pretrained YOLO checkpoint (downloads it on first use if needed)."""
    return YOLO(weights)


def fine_tune(
    data_yaml: Path,
    weights: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    project: str = "runs/holds",
    name: str = "finetune",
    **train_kwargs,
):
    """Fine-tune a pretrained YOLO model on the climbing hold dataset."""
    model = load_model(weights)
    return model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        project=project,
        name=name,
        **train_kwargs,
    )


def predict(weights: str | Path, image_path: str | Path, conf: float = 0.25) -> list[Detection]:
    """Run inference on a single image, returning hold/volume detections."""
    model = load_model(str(weights))
    results = model.predict(source=str(image_path), conf=conf, verbose=False)
    result = results[0]

    class_names = result.names
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        detections.append(
            Detection(
                class_name=class_names[class_id],
                confidence=float(box.conf.item()),
                bbox_xyxy=tuple(box.xyxy[0].tolist()),
            )
        )
    return detections


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_yaml_cmd = subparsers.add_parser("build-yaml", help="Write data.yaml for a dataset dir")
    build_yaml_cmd.add_argument("dataset_dir", type=Path)
    build_yaml_cmd.add_argument("--classes", nargs="+", default=None)

    train_cmd = subparsers.add_parser("train", help="Fine-tune YOLO on data.yaml")
    train_cmd.add_argument("data_yaml", type=Path)
    train_cmd.add_argument("--weights", default="yolov8n.pt")
    train_cmd.add_argument("--epochs", type=int, default=50)
    train_cmd.add_argument("--imgsz", type=int, default=640)

    predict_cmd = subparsers.add_parser("predict", help="Run inference on one image")
    predict_cmd.add_argument("weights", type=Path)
    predict_cmd.add_argument("image_path", type=Path)
    predict_cmd.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()

    if args.command == "build-yaml":
        path = build_data_yaml(args.dataset_dir, args.classes)
        print(f"Wrote {path}")
    elif args.command == "train":
        fine_tune(args.data_yaml, weights=args.weights, epochs=args.epochs, imgsz=args.imgsz)
    elif args.command == "predict":
        for detection in predict(args.weights, args.image_path, conf=args.conf):
            print(detection)


if __name__ == "__main__":
    _main()
