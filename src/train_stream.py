import sys
import argparse
import json
import random
import shutil
import time
import torch
import os
from pathlib import Path
import socket

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from ultralytics import YOLO
from src.config import LOG, PROJECT_ROOT, get_device, RUNS_DIR

# Set global timeout to prevent urllib/requests from hanging indefinitely
socket.setdefaulttimeout(15.0)

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)

RAW_COCO_JSON = Path.home() / "fiftyone" / "coco-2017" / "raw" / "instances_train2017.json"

# Full 80 COCO Classes used by FiftyOne/YOLO mappings
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def get_latest_run_weights(task_name, run_name_prefix):
    """Finds the last.pt weights from the most recent run of the previous shard."""
    outputs_dir = PROJECT_ROOT / "runs" / task_name / "outputs"
    if not outputs_dir.exists():
        return None
    runs = [d for d in outputs_dir.iterdir() if d.is_dir() and run_name_prefix in d.name]
    if not runs:
        return None
    latest_run = max(runs, key=lambda d: d.stat().st_mtime)
    best_pt = latest_run / "weights" / "last.pt"
    return str(best_pt) if best_pt.exists() else None


def get_checkpoint_path(task: str) -> Path:
    """Return the checkpoint JSON path for a streaming training task."""
    return RUNS_DIR / task / "checkpoint.json"


def load_checkpoint(task: str) -> int:
    """Load checkpoint to resume from a specific shard. Returns shard index or 0 if none."""
    checkpoint_path = get_checkpoint_path(task)
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r") as f:
                data = json.load(f)
                return data.get("completed_shards", 0)
        except Exception:
            pass
    return 0


def save_checkpoint(task: str, completed_shards: int):
    """Save checkpoint after completing a shard."""
    checkpoint_path = get_checkpoint_path(task)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump({"completed_shards": completed_shards, "timestamp": time.time()}, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["detect", "segment"], required=True)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit-shards", type=int, default=None, help="Stop after N shards")
    parser.add_argument("--classes", type=str, default=None, help="Comma-separated list of COCO classes to filter by (e.g., 'car,person')")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for YOLO training (reduce if OOM)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()

    import fiftyone as fo
    import fiftyone.zoo as foz
    import fiftyone.utils.random as four
    import fiftyone.utils.labels as foul
    import fiftyone.utils.coco as fouc

    fo.config.random_seed = SEED
    original_do_download = fouc._do_download

    def patched_do_download(dl_args):
        url, path = dl_args
        try:
            original_do_download(dl_args)
        except Exception as e:
            LOG.warning(f"Failed to download {url} - {e}")
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                Path(path).touch()
            except Exception:
                pass

    fouc._do_download = patched_do_download

    # 1. Fetch all image IDs
    if not RAW_COCO_JSON.exists():
        print("COCO JSON not found, downloading metadata...")
        foz.load_zoo_dataset("coco-2017", split="train", max_samples=1)

    print("Loading metadata from COCO JSON...")
    with open(RAW_COCO_JSON, "r") as f:
        data = json.load(f)

    target_classes = COCO_CLASSES
    if args.classes:
        target_classes = [c.strip() for c in args.classes.split(",") if c.strip() in COCO_CLASSES]
        print(f"Filtering for classes: {target_classes}")

        cat_name_to_id = {cat["name"]: cat["id"] for cat in data.get("categories", [])}
        target_cat_ids = {cat_name_to_id[c] for c in target_classes if c in cat_name_to_id}

        target_image_ids = set()
        for ann in data.get("annotations", []):
            if ann["category_id"] in target_cat_ids:
                target_image_ids.add(ann["image_id"])
        image_ids = list(target_image_ids)
    else:
        image_ids = [int(img["id"]) for img in data["images"]]

    random.shuffle(image_ids)

    # 2. Setup Loop Constants
    shard_size = args.shard_size
    epochs_per_shard = args.epochs

    # Working directories (will be aggressively wiped)
    temp_fo_dir = PROJECT_ROOT / "temp_coco_shard"
    temp_yolo_dir = PROJECT_ROOT / "temp_yolo_shard"

    dataset_name = "coco_streaming_shard"
    run_prefix = f"{args.task}_run"

    print(f"Total COCO images: {len(image_ids)}")
    print(f"Starting streaming training (Shard size: {shard_size})...")

    # 3. Streaming Loop
    num_shards = (len(image_ids) + shard_size - 1) // shard_size
    if args.limit_shards:
        num_shards = min(num_shards, args.limit_shards)

    # Resume from checkpoint if requested
    start_shard = 0
    if args.resume:
        start_shard = load_checkpoint(args.task)
        if start_shard > 0:
            print(f"Resuming from shard {start_shard + 1}/{num_shards}...")

    for i in range(start_shard, num_shards):
        print(f"\n{'='*50}\nProcessing Shard {i+1}/{num_shards}\n{'='*50}")

        # We start from the base model on Shard 0, or resume from Shard i-1
        if i == 0:
            model_path = "yolo11n-seg.pt" if args.task == "segment" else "yolo11n.pt"
        else:
            model_path = get_latest_run_weights(args.task, run_prefix)
            if not model_path:
                raise RuntimeError(f"Could not find weights from shard {i-1} to resume training.")
        
        print(f"Initializing YOLO with weights: {model_path}")
        model = YOLO(model_path)

        # Slice Image IDs
        shard_ids = image_ids[i * shard_size : (i + 1) * shard_size]

        # Clean prior state just in case
        if temp_yolo_dir.exists(): shutil.rmtree(temp_yolo_dir)
        if fo.dataset_exists(dataset_name):
            fo.delete_dataset(dataset_name)

        # Download Shard via FiftyOne
        label_types = ["detections"]
        if args.task == "segment":
            label_types.append("segmentations")

        print("Downloading shard images via FiftyOne...")
        dataset = foz.load_zoo_dataset(
            "coco-2017",
            split="train",
            label_types=label_types,
            classes=target_classes if args.classes else None,
            image_ids=shard_ids,
            dataset_name=dataset_name
        )

        # Filter out missing or failed (empty) images
        bad_ids = []
        for s in dataset:
            p = Path(s.filepath)
            if not p.exists() or p.stat().st_size == 0:
                bad_ids.append(s.id)
                # Ensure the dummy file is deleted
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        if bad_ids:
            print(f"Removing {len(bad_ids)} samples with missing/failed images...")
            dataset.delete_samples(bad_ids)

        # Preprocessing for segmentation
        if args.task == "segment":
            print("Converting segmentations to polygons for YOLO export...")
            foul.instances_to_polylines(dataset, in_field="segmentations", out_field="polygons")
            label_field = "polygons"
        else:
            label_field = "ground_truth"

        # Train/Val Split (within the shard)
        four.random_split(dataset, {"train": 0.9, "val": 0.1}, seed=SEED)
        
        train_view = dataset.match_tags("train")
        val_view = dataset.match_tags("val")

        print("Exporting shard to YOLO format...")
        train_view.export(
            export_dir=str(temp_yolo_dir / "train"),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field=label_field,
            classes=target_classes,
        )
        val_view.export(
            export_dir=str(temp_yolo_dir / "val"),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field=label_field,
            classes=target_classes,
        )
        
        # YOLO needs a single dataset.yaml. We'll generate one manually
        # since FiftyOne exported train and val into separate directories.
        data_yaml_path = temp_yolo_dir / "data.yaml"
        with open(data_yaml_path, "w") as f:
            f.write(f"path: {temp_yolo_dir.resolve().as_posix()}\n")
            f.write("train: train/images\n")
            f.write("val: val/images\n\n")
            f.write("names:\n")
            for idx, c in enumerate(target_classes):
                f.write(f"  {idx}: {c}\n")

        # Train Shard
        print(f"Training on Shard {i+1}...")
        model.train(
            data=str(data_yaml_path),
            epochs=epochs_per_shard,
            imgsz=640,
            batch=args.batch_size,
            project=str(PROJECT_ROOT / "runs" / args.task / "outputs"),
            name=f"{run_prefix}_shard_{i}",
            patience=10,
            device=get_device(),
        )

        # Save checkpoint for resume capability
        save_checkpoint(args.task, i + 1)
        print(f"Checkpoint saved: completed {i + 1}/{num_shards} shards")

        # Cleanup Shard
        print("Unlinking shard images and resetting fiftyone cache to prevent stale labels.json...")
        for sample in dataset:
            try:
                os.unlink(sample.filepath)
            except OSError:
                pass
        dataset.clear()
        fo.delete_dataset(dataset.name)
        shutil.rmtree(temp_yolo_dir, ignore_errors=True)
        
        # Delete info.json and labels.json so fiftyone is forced to reconstruct the annotation subsets
        # for the requested shard IDs in the next load_zoo_dataset call.
        dataset_dir = os.path.join(fo.config.dataset_zoo_dir, "coco-2017")
        info_json = os.path.join(dataset_dir, "info.json")
        if os.path.exists(info_json):
            try:
                os.remove(info_json)
            except Exception:
                pass
                
        # labels.json is inside train/ or validation/ depending on split
        labels_json_train = os.path.join(dataset_dir, "train", "labels.json")
        if os.path.exists(labels_json_train):
            try:
                os.remove(labels_json_train)
            except Exception:
                pass
        
        labels_json_val = os.path.join(dataset_dir, "validation", "labels.json")
        if os.path.exists(labels_json_val):
            try:
                os.remove(labels_json_val)
            except Exception:
                pass

    print("Finished streaming pipeline!")


if __name__ == "__main__":
    main()
