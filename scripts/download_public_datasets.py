"""Helper for pulling public climbing-hold datasets into data/external/.

Usage:
    python scripts/download_public_datasets.py --list
    python scripts/download_public_datasets.py --roboflow-project <workspace>/<project> --version 1
    python scripts/download_public_datasets.py --kaggle-dataset <owner>/<dataset-slug>

On Databricks, point --output-dir at a Unity Catalog volume (or DBFS path)
instead of letting it default to the local repo's data/external/ - the
command is otherwise identical, so you can literally re-run the same line
from a Databricks notebook cell to pull a dataset directly onto the cluster
without ever moving the (possibly multi-GB) files through git or by hand:

    python scripts/download_public_datasets.py --roboflow-project <ws>/<proj> \
        --version 2 --output-dir /Volumes/<catalog>/<schema>/climbing_data/external
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

EXTERNAL_DIR = Path(__file__).resolve().parent.parent / "data" / "external"

KNOWN_CANDIDATES = [
    (
        "Roboflow Universe search",
        "https://universe.roboflow.com/search?q=climbing%20holds",
        "Search Roboflow Universe directly; several public 'climbing hold detection' "
        "projects exist with bounding boxes for holds/volumes. Pick one with decent "
        "image count and license that allows reuse (check each project's license tab).",
    ),
    (
        "Kaggle search",
        "https://www.kaggle.com/search?q=climbing+hold",
        "Search Kaggle for climbing hold / bouldering wall datasets. Quality and size "
        "vary a lot - inspect sample images before committing to one.",
    ),
]


def list_candidates() -> None:
    print("Known places to look (verify availability/license yourself):\n")
    for name, url, note in KNOWN_CANDIDATES:
        print(f"- {name}\n    {url}\n    {note}\n")


def download_roboflow(project_slug: str, version: int, external_dir: Path) -> None:
    try:
        from roboflow import Roboflow
    except ImportError as e:
        raise SystemExit("pip install roboflow first") from e

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in your environment first")

    workspace, project = project_slug.split("/")
    rf = Roboflow(api_key=api_key)
    ws = rf.workspace(workspace)
    proj = ws.project(project)
    dataset = proj.version(version).download("yolov8", location=str(external_dir / project))
    print(f"Downloaded to: {dataset.location}")


def download_kaggle(dataset_slug: str, external_dir: Path) -> None:
    try:
        import kaggle
    except ImportError as e:
        raise SystemExit("pip install kaggle first (and set up ~/.kaggle/kaggle.json)") from e

    target = external_dir / dataset_slug.split("/")[-1]
    target.mkdir(parents=True, exist_ok=True)
    kaggle.api.dataset_download_files(dataset_slug, path=str(target), unzip=False)

    zips = list(target.glob("*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
        z.unlink()
    print(f"Downloaded and extracted to: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="List known dataset sources")
    parser.add_argument("--roboflow-project", type=str, help="<workspace>/<project>")
    parser.add_argument("--version", type=int, default=1, help="Roboflow dataset version")
    parser.add_argument("--kaggle-dataset", type=str, help="<owner>/<dataset-slug>")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXTERNAL_DIR,
        help="Where to download into. Defaults to data/external/ in this repo; "
        "point this at a Unity Catalog volume / DBFS path when running on Databricks.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.list or not (args.roboflow_project or args.kaggle_dataset):
        list_candidates()
        return

    if args.roboflow_project:
        download_roboflow(args.roboflow_project, args.version, args.output_dir)

    if args.kaggle_dataset:
        download_kaggle(args.kaggle_dataset, args.output_dir)


if __name__ == "__main__":
    main()
