# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 1: hold detection + hold-type classification fine-tuning
# MAGIC
# MAGIC Run this top-to-bottom on a **GPU cluster** (Databricks Runtime ML, GPU).
# MAGIC Fill in the 3 widgets below first, then Run All.
# MAGIC
# MAGIC What this notebook does, in order:
# MAGIC 1. Install project dependencies
# MAGIC 2. Download the 2 known-good public datasets straight into a volume (no git, no manual upload)
# MAGIC 3. Sanity-check them (image/class counts, imbalance warning)
# MAGIC 4. Fine-tune a YOLO hold/volume detector
# MAGIC 5. Fine-tune a YOLO hold-type classifier (crimp/jug/pinch/pocket/sloper/foot)
# MAGIC 6. Validate both (mAP) and visually spot-check a few predictions
# MAGIC 7. Combine both models: detect holds on a full photo, then classify each one's type
# MAGIC 8. Leaves a ready-to-run (but currently commented out) last cell for later, once
# MAGIC    you have your own gym photos - don't run that one yet.
# MAGIC
# MAGIC Note: if validation/training logs show a "Slow image access" warning about
# MAGIC mounted storage, that's Unity Catalog volumes being network-backed, not a
# MAGIC bug - harmless for a small dataset like this, but for a much bigger future
# MAGIC dataset consider copying it to `/local_disk0/` on the cluster first.

# COMMAND ----------

dbutils.widgets.text("repo_root", "/Workspace/Repos/<you>/climbing-route-generation", "1. Repo root (Databricks Repos path)")
dbutils.widgets.text("data_root", "/Volumes/main/climbing/climbing_data", "2. Where to store data+runs (Unity Catalog volume or /dbfs/... path)")
dbutils.widgets.text("roboflow_api_key", "", "3. Roboflow API key (from roboflow.com account settings)")

REPO_ROOT = dbutils.widgets.get("repo_root")
DATA_ROOT = dbutils.widgets.get("data_root")
ROBOFLOW_API_KEY = dbutils.widgets.get("roboflow_api_key")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install dependencies
# MAGIC
# MAGIC If this cell fails with a network/proxy error, your workspace likely blocks
# MAGIC general internet egress (common on locked-down corporate workspaces) - that's
# MAGIC a workspace-admin question, not a code bug. Ask IT/data platform team to
# MAGIC allowlist pypi.org and universe.roboflow.com if so.

# COMMAND ----------

import subprocess
import sys

repo_root = dbutils.widgets.get("repo_root")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-r", f"{repo_root}/requirements.txt"],
    check=True,
)
dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
from pathlib import Path

REPO_ROOT = dbutils.widgets.get("repo_root")
DATA_ROOT = dbutils.widgets.get("data_root")
ROBOFLOW_API_KEY = dbutils.widgets.get("roboflow_api_key")

sys.path.append(f"{REPO_ROOT}/src")
sys.path.append(f"{REPO_ROOT}/scripts")
os.environ["ROBOFLOW_API_KEY"] = ROBOFLOW_API_KEY

external_dir = Path(DATA_ROOT) / "external"
runs_dir = Path(DATA_ROOT) / "runs"
external_dir.mkdir(parents=True, exist_ok=True)

print(f"Data will land under: {external_dir}")
print(f"Training runs will land under: {runs_dir}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Download the datasets
# MAGIC
# MAGIC These are the two verified-good datasets from the project's literature/dataset
# MAGIC review - see `docs/literature_review.md` for how they were chosen. Skipping
# MAGIC Kaggle entirely: the one candidate there turned out to need an 11.97GB download
# MAGIC for ~19 usable labeled images, not worth it next to these two.

# COMMAND ----------

from download_public_datasets import download_roboflow

# Generic hold/volume detector dataset (1,585 images, 2 classes: "0"=hold, "1"=volume,
# heavily imbalanced ~19.5:1 hold:volume - expect weaker volume detection).
download_roboflow("blackcreed-xpgxh/climbing-holds-and-volumes", version=2, external_dir=external_dir)

# Hold-type classifier dataset (406 images, 6 classes: crimp/foot/jug/pinch/pocket/sloper).
download_roboflow("capstone-kz2o9/hold-classification", version=1, external_dir=external_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Sanity-check what we got

# COMMAND ----------

from inspect_dataset import inspect, print_report

holds_dataset_dir = external_dir / "climbing-holds-and-volumes"
types_dataset_dir = external_dir / "hold-classification"

print_report(inspect(holds_dataset_dir))
print()
print_report(inspect(types_dataset_dir))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Fine-tune the hold/volume detector
# MAGIC
# MAGIC Roboflow's export already includes a ready-to-use `data.yaml`, so we point
# MAGIC straight at it rather than building our own.

# COMMAND ----------

from climbing_route_gen.perception.detect_holds import fine_tune

holds_results = fine_tune(
    data_yaml=holds_dataset_dir / "data.yaml",
    weights="yolov8n.pt",
    epochs=50,
    imgsz=640,
    project=str(runs_dir / "holds"),
    name="finetune",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Fine-tune the hold-type classifier
# MAGIC
# MAGIC Separate model, separate run - this is the detect-then-classify two-stage
# MAGIC design from the proposal, not one combined model.

# COMMAND ----------

types_results = fine_tune(
    data_yaml=types_dataset_dir / "data.yaml",
    weights="yolov8n.pt",
    epochs=50,
    imgsz=640,
    project=str(runs_dir / "hold_types"),
    name="finetune",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Validate (mAP) + visual spot-check

# COMMAND ----------

from climbing_route_gen.perception.validate import compute_map

holds_weights = runs_dir / "holds" / "finetune" / "weights" / "best.pt"
types_weights = runs_dir / "hold_types" / "finetune" / "weights" / "best.pt"

print("Hold/volume detector:", compute_map(holds_weights, holds_dataset_dir / "data.yaml"))
print("Hold-type classifier:", compute_map(types_weights, types_dataset_dir / "data.yaml"))

# COMMAND ----------

import matplotlib.pyplot as plt
import cv2

from climbing_route_gen.perception.detect_holds import predict
from climbing_route_gen.perception.validate import draw_detections

sample_images = sorted((holds_dataset_dir / "test" / "images").glob("*"))[:3]

for image_path in sample_images:
    detections = predict(holds_weights, image_path, conf=0.25)
    annotated_path = runs_dir / "preview" / image_path.name
    draw_detections(image_path, detections, annotated_path)

    img = cv2.cvtColor(cv2.imread(str(annotated_path)), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.title(f"{image_path.name} - {len(detections)} detections")
    plt.axis("off")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Combine both models: detect, then classify each hold's type
# MAGIC
# MAGIC Important: the type classifier was trained on single-hold close-up crops
# MAGIC (one hold, roughly centered, per image) - NOT on full multi-hold wall
# MAGIC photos. Running it directly on a whole wall photo doesn't match what it
# MAGIC learned. The correct way to use it is detect-then-crop-then-classify,
# MAGIC which `classify_holds` does: run the detector on the full photo, then for
# MAGIC each detected *hold* (not volume - the classifier has no volume class),
# MAGIC crop it out and classify just that crop.

# COMMAND ----------

from climbing_route_gen.perception.classify_holds import classify_holds

sample_image = sample_images[0]
all_detections = predict(holds_weights, sample_image, conf=0.25)

# Class "0" = hold, "1" = volume in this dataset's data.yaml - only holds go
# through the type classifier.
hold_only = [d for d in all_detections if d.class_name == "0"]
typed_detections = classify_holds(sample_image, hold_only, classifier_weights=types_weights)

annotated_path = runs_dir / "preview" / f"typed_{sample_image.name}"
draw_detections(sample_image, typed_detections, annotated_path)

img = cv2.cvtColor(cv2.imread(str(annotated_path)), cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 10))
plt.imshow(img)
plt.title(f"{sample_image.name} - {len(typed_detections)} typed holds")
plt.axis("off")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Later: check generalization to your own gym
# MAGIC
# MAGIC **Don't run this yet.** Come back to this cell once you've taken your own
# MAGIC gym wall photos (with the ArUco marker) and uploaded them somewhere under
# MAGIC `DATA_ROOT` (e.g. `{DATA_ROOT}/raw/wall_photos/`). This is the real test:
# MAGIC does a model trained on someone else's gym actually work on yours?

# COMMAND ----------

# my_photos_dir = Path(DATA_ROOT) / "raw" / "wall_photos"
# for image_path in sorted(my_photos_dir.glob("*"))[:5]:
#     detections = predict(holds_weights, image_path, conf=0.25)
#     hold_only = [d for d in detections if d.class_name == "0"]
#     typed_detections = classify_holds(image_path, hold_only, classifier_weights=types_weights)
#     annotated_path = runs_dir / "preview_own_gym" / image_path.name
#     draw_detections(image_path, typed_detections, annotated_path)
#     img = cv2.cvtColor(cv2.imread(str(annotated_path)), cv2.COLOR_BGR2RGB)
#     plt.figure(figsize=(8, 8))
#     plt.imshow(img)
#     plt.title(f"{image_path.name} - {len(typed_detections)} typed holds")
#     plt.axis("off")
#     plt.show()
