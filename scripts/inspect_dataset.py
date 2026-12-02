"""Sanity-check a downloaded YOLO-format dataset before training on it.

Works on anything with the standard Ultralytics/Roboflow layout:
    <dataset_dir>/data.yaml
    <dataset_dir>/{train,valid,test}/images/*
    <dataset_dir>/{train,valid,test}/labels/*.txt   (one line per box: class_id cx cy w h)

Usage:
    python scripts/inspect_dataset.py data/external/climbing-holds-and-volumes
    python scripts/inspect_dataset.py data/external/hold-classification
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml

SPLITS = ("train", "valid", "test")


def load_class_names(dataset_dir: Path) -> list[str]:
    data_yaml = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    names = data_yaml["names"]
    # Roboflow exports `names` as a list; our own build_data_yaml exports a dict - handle both.
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def count_split(dataset_dir: Path, split: str, class_names: list[str]) -> dict:
    images_dir = dataset_dir / split / "images"
    labels_dir = dataset_dir / split / "labels"

    if not images_dir.exists():
        return {"images": 0, "boxes": 0, "per_class": {}}

    image_count = sum(1 for _ in images_dir.iterdir() if _.is_file())

    per_class: Counter[str] = Counter()
    box_count = 0
    for label_file in labels_dir.glob("*.txt") if labels_dir.exists() else []:
        for line in label_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            class_id = int(line.split()[0])
            per_class[class_names[class_id]] += 1
            box_count += 1

    return {"images": image_count, "boxes": box_count, "per_class": dict(per_class)}


def inspect(dataset_dir: Path) -> dict:
    class_names = load_class_names(dataset_dir)
    return {
        "dataset_dir": str(dataset_dir),
        "classes": class_names,
        "splits": {split: count_split(dataset_dir, split, class_names) for split in SPLITS},
    }


def print_report(report: dict) -> None:
    print(f"Dataset: {report['dataset_dir']}")
    print(f"Classes ({len(report['classes'])}): {', '.join(report['classes'])}\n")

    total_images = 0
    total_per_class: Counter[str] = Counter()

    for split, stats in report["splits"].items():
        total_images += stats["images"]
        total_per_class.update(stats["per_class"])
        print(f"  {split:6s}  images={stats['images']:5d}  boxes={stats['boxes']:6d}")
        for class_name, count in sorted(stats["per_class"].items()):
            print(f"           {class_name:12s} {count}")

    print(f"\n  TOTAL   images={total_images}")
    for class_name, count in sorted(total_per_class.items()):
        print(f"          {class_name:12s} {count}")

    if total_per_class:
        smallest = min(total_per_class.values())
        largest = max(total_per_class.values())
        if largest > 0 and smallest / largest < 0.2:
            print(
                "\n  WARNING: class counts are heavily imbalanced "
                f"(smallest={smallest}, largest={largest}) - expect the detector "
                "to under-perform on the rare classes unless you address this "
                "(oversampling, class weights, or just more data for them)."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()

    report = inspect(args.dataset_dir)
    print_report(report)


if __name__ == "__main__":
    main()
