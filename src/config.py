"""
Central configuration module for Multi-Task Vision Pipeline.
Handles path resolution, environment variable overrides, weights discovery,
device auto-detection, and logging setup without relying on hardcoded absolute paths.
"""

import os
import sys
import logging
import json
from pathlib import Path
from typing import Optional, Dict, Any

import torch

# Configure logging early
def setup_logging(level: int = None) -> logging.Logger:
    """
    Configure project-wide logging with sensible defaults.

    Log level priority:
    1. LOG_LEVEL environment variable
    2. LOGGING_LEVEL environment variable
    3. Default: INFO
    """
    if level is None:
        env_level = os.getenv("LOG_LEVEL") or os.getenv("LOGGING_LEVEL", "INFO").upper()
        level = getattr(logging, env_level, logging.INFO)

    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Project logger
    logger = logging.getLogger("vision_pipeline")
    logger.setLevel(level)

    return logger


# Initialize logger
LOG = setup_logging()

# Project Base Directory & Sys Path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Standard Directories
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = PROJECT_ROOT / "runs"
SRC_DIR = PROJECT_ROOT / "src"

# Default Model Weights
DEFAULT_DETECT_WEIGHT = PROJECT_ROOT / "yolo11n.pt"
DEFAULT_SEGMENT_WEIGHT = PROJECT_ROOT / "yolo11n-seg.pt"

# Ensure essential output directory exists
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """
    Auto-detect optimal computing device (cuda or cpu).

    Returns:
        "0" for CUDA device 0, "cpu" for CPU
    """
    device = "0" if torch.cuda.is_available() else "cpu"
    LOG.debug(f"Device detection: using {device}")
    return device


def validate_path_security(path_str: str, allow_absolute: bool = True) -> Path:
    """
    Validates a file path for security (path traversal protection).

    Args:
        path_str: Path string to validate
        allow_absolute: Whether to allow absolute paths

    Returns:
        Validated Path object

    Raises:
        ValueError: If path is invalid or potentially malicious
    """
    if not path_str or not path_str.strip():
        raise ValueError("Empty path provided")

    # Check for path traversal attempts and URI schemes
    dangerous_patterns = ["../", "..\\", "\0", "://"]
    for pattern in dangerous_patterns:
        if pattern in path_str:
            raise ValueError(f"Path traversal detected in: {path_str}")

    path = Path(path_str).resolve()

    # Optionally restrict to project directory for relative paths
    if not allow_absolute and path.is_absolute():
        cwd = Path.cwd().resolve()
        try:
            path.relative_to(cwd)
        except ValueError:
            raise ValueError(f"Path must be relative to project directory: {path_str}")

    return path


def load_run_metadata(run_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load metadata from a training run directory.

    Args:
        run_dir: Path to the run directory

    Returns:
        Dictionary with run metadata or None if not found
    """
    metadata_path = run_dir / "run_metadata.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, "r") as f:
                return json.load(f)
        except Exception as e:
            LOG.warning(f"Failed to load run metadata: {e}")
    return None


def get_latest_weights(task: str = "detect", run_prefix: str = None) -> str:
    """
    Locates the latest weights for a task.
    Search precedence:
    1. Latest run in runs/{task}/outputs/*_{task}_run*/weights/last.pt
    2. Root directory pre-trained weight file (yolo11n.pt / yolo11n-seg.pt)
    3. src directory weight file
    4. Fallback to Ultralytics pre-trained model (downloads automatically)
    """
    prefix = run_prefix or f"{task}_run"
    base_outputs = RUNS_DIR / task / "outputs"

    if base_outputs.exists():
        runs = [d for d in base_outputs.iterdir() if d.is_dir() and prefix in d.name]
        if runs:
            latest_run = max(runs, key=lambda d: d.stat().st_mtime)
            # Check for last.pt first (from streaming training), then best.pt
            last_pt = latest_run / "weights" / "last.pt"
            best_pt = latest_run / "weights" / "best.pt"
            if last_pt.exists():
                return str(last_pt)
            if best_pt.exists():
                return str(best_pt)

    # Fallback to local pretrained weights in root or src
    filename = "yolo11n.pt" if task == "detect" else "yolo11n-seg.pt"
    root_weight = PROJECT_ROOT / filename
    if root_weight.exists():
        return str(root_weight)

    src_weight = SRC_DIR / filename
    if src_weight.exists():
        return str(src_weight)

    # Default fallback string for Ultralytics auto-download
    return filename


def get_data_yaml_path() -> Path:
    """
    Returns the path to the primary dataset configuration YAML.
    Ensures the path entry in data.yaml is dynamically pointing to the project's data/coco_subset directory.
    """
    data_yaml = CONFIGS_DIR / "data.yaml"
    coco_subset_dir = DATA_DIR / "coco_subset"

    COCO_CLASSES = [
        "person", "car", "dog", "cat", "bicycle", "bus", "traffic light"
    ]

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(data_yaml, "w") as f:
        f.write(f"path: {coco_subset_dir.as_posix()}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n\n")
        f.write("names:\n")
        for idx, cname in enumerate(COCO_CLASSES):
            f.write(f"  {idx}: {cname}\n")

    return data_yaml
