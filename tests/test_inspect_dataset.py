import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from inspect_dataset import inspect, load_class_names  # noqa: E402


def _make_dataset(tmp_path: Path, names) -> Path:
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "train" / "images").mkdir(parents=True)
    (dataset_dir / "train" / "labels").mkdir(parents=True)
    (dataset_dir / "valid" / "images").mkdir(parents=True)
    (dataset_dir / "valid" / "labels").mkdir(parents=True)

    (dataset_dir / "data.yaml").write_text(
        yaml.safe_dump({"names": names, "nc": len(names)}), encoding="utf-8"
    )

    # Two train images: one with 2 boxes (class 0, class 1), one with 1 box (class 0).
    (dataset_dir / "train" / "images" / "a.jpg").write_bytes(b"")
    (dataset_dir / "train" / "images" / "b.jpg").write_bytes(b"")
    (dataset_dir / "train" / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n1 0.3 0.3 0.1 0.1\n", encoding="utf-8"
    )
    (dataset_dir / "train" / "labels" / "b.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    # One valid image with no labels file at all (shouldn't crash).
    (dataset_dir / "valid" / "images" / "c.jpg").write_bytes(b"")

    return dataset_dir


def test_load_class_names_from_list(tmp_path):
    dataset_dir = _make_dataset(tmp_path, ["hold", "volume"])
    assert load_class_names(dataset_dir) == ["hold", "volume"]


def test_load_class_names_from_dict(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "hold", 1: "volume"}}), encoding="utf-8"
    )
    assert load_class_names(dataset_dir) == ["hold", "volume"]


def test_inspect_counts_images_and_boxes_per_class(tmp_path):
    dataset_dir = _make_dataset(tmp_path, ["hold", "volume"])

    report = inspect(dataset_dir)

    assert report["classes"] == ["hold", "volume"]
    assert report["splits"]["train"]["images"] == 2
    assert report["splits"]["train"]["boxes"] == 3
    assert report["splits"]["train"]["per_class"] == {"hold": 2, "volume": 1}
    assert report["splits"]["valid"]["images"] == 1
    assert report["splits"]["valid"]["boxes"] == 0
    assert report["splits"]["test"]["images"] == 0


def test_inspect_missing_split_does_not_crash(tmp_path):
    dataset_dir = _make_dataset(tmp_path, ["hold", "volume"])
    report = inspect(dataset_dir)
    assert report["splits"]["test"] == {"images": 0, "boxes": 0, "per_class": {}}
