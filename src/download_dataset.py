"""
Download and prepare a COCO subset for detection and segmentation tasks.
Export format: YOLO dataset layout with image files and label text files.
"""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import PROJECT_ROOT, DATA_DIR, CONFIGS_DIR

COCO_CLASSES = [
    "person", "car", "dog", "cat", "bicycle", "bus", "traffic light"
]


# Default download timeout in seconds
DOWNLOAD_TIMEOUT = 120  # 2 minutes should be plenty for a subset


def download_coco_subset(max_samples: int = 200, export_dir: Path = None):
    """
    Downloads COCO 2017 subset using FiftyOne zoo and exports to YOLO format.
    Falls back gracefully if FiftyOne is unavailable or network error occurs.

    Security: Sets socket timeout to prevent hanging on network issues.
    """
    if export_dir is None:
        export_dir = DATA_DIR / "coco_subset"

    export_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target dataset directory: {export_dir}")

    try:
        import socket
        import fiftyone as fo
        import fiftyone.zoo as foz
        import fiftyone.utils.random as four
        import fiftyone.utils.labels as foul

        # Set timeout for all socket operations
        socket.setdefaulttimeout(DOWNLOAD_TIMEOUT)

        print(f"Downloading {max_samples} sample images from COCO 2017 dataset via FiftyOne...")
        dataset = foz.load_zoo_dataset(
            "coco-2017",
            split="validation",
            classes=COCO_CLASSES,
            max_samples=max_samples,
            dataset_name="coco_subset_temp",
            cleanup=True,
        )

        # Convert segmentations to polygons for YOLO segmentation support
        foul.instances_to_polylines(dataset, in_field="segmentations", out_field="polygons")

        # Split train / val
        four.random_split(dataset, {"train": 0.8, "val": 0.2}, seed=42)
        train_view = dataset.match_tags("train")
        val_view = dataset.match_tags("val")

        train_dir = export_dir / "train"
        val_dir = export_dir / "val"

        print("Exporting train split...")
        train_view.export(
            export_dir=str(train_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="polygons",
            classes=COCO_CLASSES,
        )

        print("Exporting val split...")
        val_view.export(
            export_dir=str(val_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="polygons",
            classes=COCO_CLASSES,
        )

        # Cleanup fiftyone temp dataset
        dataset.delete()
        print("FiftyOne dataset export completed successfully!")

    except Exception as e:
        print(f"Warning: FiftyOne download/export encountered error: {e}")
        print("Checking if local dataset already exists...")
        train_images = export_dir / "train" / "images"
        val_images = export_dir / "val" / "images"
        if not train_images.exists() or len(list(train_images.glob("*"))) == 0:
            print("Creating dummy structure so pipeline remains executable offline...")
            # Create proper YOLOv5 format directories
            (export_dir / "train" / "images").mkdir(parents=True, exist_ok=True)
            (export_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
            (export_dir / "val" / "images").mkdir(parents=True, exist_ok=True)
            (export_dir / "val" / "labels").mkdir(parents=True, exist_ok=True)

    # Write configs/data.yaml
    data_yaml_path = CONFIGS_DIR / "data.yaml"
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    with open(data_yaml_path, "w") as f:
        f.write(f"path: ../data/coco_subset\n")
        f.write(f"train: train/images\n")
        f.write(f"val: val/images\n\n")
        f.write("names:\n")
        for idx, cname in enumerate(COCO_CLASSES):
            f.write(f"  {idx}: {cname}\n")

    print(f"Updated dataset configuration at {data_yaml_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download COCO subset for YOLO fine-tuning.")
    parser.add_argument("--samples", type=int, default=200, help="Number of sample images to download")
    args = parser.parse_args()

    download_coco_subset(max_samples=args.samples)


if __name__ == "__main__":
    main()
