"""
Fine-tune YOLO11 segmentation head on dataset.

Usage:
    python src/train_segment.py --epochs 3 --batch-size 16
"""

import sys
import argparse
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from ultralytics import YOLO

from src.config import (
    PROJECT_ROOT,
    RUNS_DIR,
    get_data_yaml_path,
    get_device,
    LOG,
)


def train_segmentation(epochs: int = 3, batch_size: int = 16, imgsz: int = 640) -> object:
    """
    Train YOLO11 segmentation model.

    Args:
        epochs: Number of training epochs
        batch_size: Training batch size
        imgsz: Image size for training

    Returns:
        YOLO training results object

    Raises:
        FileNotFoundError: If data config doesn't exist
        ValueError: If hyper-parameters are invalid
    """
    # Validate parameters
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if imgsz < 32:
        raise ValueError(f"imgsz must be >= 32, got {imgsz}")

    LOG.info(f"Starting segmentation training: epochs={epochs}, batch_size={batch_size}, imgsz={imgsz}")

    data_config = get_data_yaml_path()
    if not data_config.exists():
        LOG.error(f"Data YAML configuration not found at {data_config}")
        raise FileNotFoundError(f"Data YAML configuration not found at {data_config}")

    # Weight path resolution - prefer local weights, fall back to Ultralytics download
    model_path = PROJECT_ROOT / "yolo11n-seg.pt"
    if not model_path.exists():
        model_path = "yolo11n-seg.pt"  # Will auto-download from Ultralytics
        LOG.info("Local weights not found, will use auto-downloaded model")

    LOG.info(f"Loading segmentation model from: {model_path}")
    model = YOLO(str(model_path))

    project_dir = RUNS_DIR / "segment" / "outputs"
    project_dir.mkdir(parents=True, exist_ok=True)

    LOG.info(f"Training output directory: {project_dir}")
    LOG.info(f"Training device: {get_device()}")

    results = model.train(
        data=str(data_config),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        project=str(project_dir),
        name="segment_run",
        patience=10,
        device=get_device(),
        exist_ok=True,
    )

    LOG.info("Segmentation training completed successfully!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11 Instance Segmentation head.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    args = parser.parse_args()

    train_segmentation(epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
