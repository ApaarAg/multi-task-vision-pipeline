"""
Evaluate detection and segmentation models and produce a comparison table
(accuracy vs speed) saved to outputs/comparison_table.csv.

Usage:
    python src/evaluate.py

Features:
- A/B testing: Compare multiple model versions
- Model Registry: Track performance over time
- Prometheus metrics: Expose metrics for monitoring
"""

import sys
import time
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.config import (
    PROJECT_ROOT,
    OUTPUTS_DIR,
    get_latest_weights,
    get_data_yaml_path,
    get_device,
    LOG,
)


class ModelRegistry:
    """
    A/B Testing Registry for Model Performance Tracking

    Production-grade model versioning and performance monitoring.
    Tracks model variants, their performance metrics, and deployment status.
    """

    REGISTRY_FILE = OUTPUTS_DIR / "model_registry.json"

    def __init__(self):
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict:
        """Load registry from disk or create initial structure."""
        if self.REGISTRY_FILE.exists():
            try:
                with open(self.REGISTRY_FILE, 'r') as f:
                    return json.load(f)
            except:
                pass

        return {
            "models": {},
            "evaluations": [],
            "active_version": None
        }

    def save_registry(self):
        """Persist registry to disk."""
        self.REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(self.REGISTRY_FILE, 'w') as f:
            json.dump(self.registry, f, indent=2)

    def register_model(self, name: str, detect_weights: str, segment_weights: str,
                       description: str = "", performance: Dict = None):
        """
        Register a new model version.

        Args:
            name: Model version name (e.g., "v1.0", "v1.1-seg-shared")
            detect_weights: Path or Ultralytics name for detection weights
            segment_weights: Path or Ultralytics name for segmentation weights
            description: Human-readable description
            performance: Initial performance metrics (optional)
        """
        self.registry["models"][name] = {
            "name": name,
            "detect_weights": detect_weights,
            "segment_weights": segment_weights,
            "description": description,
            "created_at": datetime.now().isoformat(),
            "performance": performance or {},
            "status": "staging"  # staging, active, deprecated
        }
        self.save_registry()
        LOG.info(f"Registered model: {name}")

    def record_evaluation(self, model_name: str, metrics: Dict):
        """Record an evaluation run for a model."""
        evaluation = {
            "timestamp": datetime.now().isoformat(),
            "model_name": model_name,
            **metrics
        }
        self.registry["evaluations"].append(evaluation)

        # Update model's performance in registry
        if model_name in self.registry["models"]:
            self.registry["models"][model_name]["performance"] = metrics

        self.save_registry()

    def set_active(self, model_name: str):
        """Set a model as active production version."""
        if model_name in self.registry["models"]:
            for name, meta in self.registry["models"].items():
                if meta.get("status") == "active" and name != model_name:
                    meta["status"] = "deprecated"
            self.registry["active_version"] = model_name
            self.registry["models"][model_name]["status"] = "active"
            self.save_registry()
            LOG.info(f"Set {model_name} as active model")

    def get_active(self) -> Optional[str]:
        """Get the active model version name."""
        return self.registry.get("active_version")

    def compare_models(self, model_names: List[str]) -> pd.DataFrame:
        """Compare performance metrics of multiple models."""
        results = []
        for name in model_names:
            if name in self.registry["models"]:
                perf = self.registry["models"][name].get("performance", {})
                results.append({
                    "model": name,
                    **perf
                })
        return pd.DataFrame(results)

    def get_prometheus_metrics(self) -> str:
        """
        Generate Prometheus-compatible metrics.

        Returns metrics in format:
        # TYPE metric_name type
        metric_name{labels} value
        """
        lines = []
        lines.append("# HELP model_accuracy_map50 YOLO model mAP50 accuracy")
        lines.append("# TYPE model_accuracy_map50 gauge")

        for name, data in self.registry["models"].items():
            safe_name = str(name).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "")
            perf = data.get("performance", {})
            if "map50" in perf:
                lines.append(f'model_accuracy_map50{{model="{safe_name}"}} {perf["map50"]}')

        lines.append("# HELP model_inference_speed_ms Model inference speed in ms")
        lines.append("# TYPE model_inference_speed_ms gauge")

        for name, data in self.registry["models"].items():
            safe_name = str(name).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "")
            perf = data.get("performance", {})
            if "ms_per_image" in perf:
                lines.append(f'model_inference_speed_ms{{model="{safe_name}"}} {perf["ms_per_image"]}')

        return "\n".join(lines)


# Global registry instance
_registry = None


def get_registry() -> ModelRegistry:
    """Get or create the global registry instance."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


def benchmark_speed(model: YOLO, n_runs: int = 30, warmup: int = 5) -> float:
    """
    Measures average inference speed (ms per image) on a standard 640x640 batch.

    Uses warmup runs to stabilize GPU memory and kernel compilation costs.

    Args:
        model: YOLO model instance
        n_runs: Number of benchmark runs (default: 30)
        warmup: Number of warmup runs (default: 5)

    Returns:
        Average inference time in milliseconds
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")

    # Create a more realistic test image
    # Using a patterned image instead of pure noise to better represent real-world inputs
    dummy = np.random.randint(0, 255, (640, 640, 3), dtype="uint8")
    device = get_device()

    LOG.debug(f"Running {warmup} warmup iterations on {device}")

    # Warmup runs to stabilize GPU/CUDA kernel compilation
    for i in range(warmup):
        model.predict(dummy, verbose=False, device=device)

    LOG.debug(f"Running {n_runs} benchmark iterations")

    start = time.time()
    for _ in range(n_runs):
        model.predict(dummy, verbose=False, device=device)
    elapsed = time.time() - start

    avg_ms = (elapsed / n_runs) * 1000.0
    LOG.info(f"Speed benchmark: {avg_ms:.2f}ms per image ({n_runs} runs)")
    return avg_ms


def evaluate_model(model_weights: str, task_name: str, data_config: Path) -> dict:
    """
    Evaluate a single model and return metrics dictionary.

    Args:
        model_weights: Path to model weights or Ultralytics model name
        task_name: "detect" or "segment"
        data_config: Path to data YAML configuration

    Returns:
        Dictionary with model metrics, or None if evaluation failed
    """
    try:
        LOG.info(f"Loading {task_name} model: {model_weights}")
        model = YOLO(model_weights)

        LOG.info(f"Benchmarking inference speed...")
        speed_ms = benchmark_speed(model)

        metrics = {
            "model": f"YOLO11n-{task_name}",
            "task": task_name,
            "mAP50": 0.0,
            "mAP50-95": 0.0,
            "mask_mAP50-95": "N/A",
            "ms_per_image": round(speed_ms, 2),
        }

        if data_config.exists():
            try:
                LOG.info(f"Running validation on dataset...")
                val_metrics = model.val(data=str(data_config), device=get_device(), verbose=False)
                metrics["mAP50"] = round(float(val_metrics.box.map50), 4)
                metrics["mAP50-95"] = round(float(val_metrics.box.map), 4)

                # For segmentation models, also get mask mAP
                if task_name == "segment" and hasattr(val_metrics, "seg") and val_metrics.seg is not None:
                    metrics["mask_mAP50-95"] = round(float(val_metrics.seg.map), 4)
                    metrics["task"] = "segmentation"

                LOG.info(f"{task_name} mAP50: {metrics['mAP50']}, mAP50-95: {metrics['mAP50-95']}")

            except Exception as val_err:
                LOG.warning(f"Validation on dataset skipped/failed: {val_err}")

        return metrics

    except Exception as e:
        LOG.error(f"Error evaluating {task_name} model: {e}")
        return None


def register_new_model(model_name: str, detect_weights: str = None, segment_weights: str = None):
    """
    Register a new model version for A/B testing.
    Uses model weights to automatically discover the model path.
    """
    registry = get_registry()

    if detect_weights is None:
        detect_weights = get_latest_weights("detect")
    if segment_weights is None:
        segment_weights = get_latest_weights("segment")

    registry.register_model(
        name=model_name,
        detect_weights=detect_weights,
        segment_weights=segment_weights,
        description=f"Auto-registered model {model_name}",
        performance={"status": "needs_evaluation"}
    )
    return registry


def main():
    """Run model evaluation and generate comparison table."""
    data_config = get_data_yaml_path()
    results = []
    registry = get_registry()

    detect_weights = get_latest_weights("detect")
    segment_weights = get_latest_weights("segment")

    LOG.info(f"Data Config: {data_config}")
    LOG.info(f"Detection Weights: {detect_weights}")
    LOG.info(f"Segmentation Weights: {segment_weights}")

    # 1. Evaluate Detection Model
    det_result = evaluate_model(detect_weights, "detect", data_config)
    if det_result:
        results.append(det_result)
        registry.record_evaluation("detect", {
            "map50": det_result.get("mAP50", 0),
            "map50_95": det_result.get("mAP50-95", 0),
            "ms_per_image": det_result.get("ms_per_image", 0)
        })

    # 2. Evaluate Segmentation Model
    seg_result = evaluate_model(segment_weights, "segment", data_config)
    if seg_result:
        results.append(seg_result)
        registry.record_evaluation("segment", {
            "map50": seg_result.get("mAP50", 0),
            "mAP50-95": seg_result.get("mAP50-95", 0),
            "ms_per_image": seg_result.get("ms_per_image", 0),
            "mask_map50_95": seg_result.get("mask_mAP50-95", 0) if seg_result.get("mask_mAP50-95") != "N/A" else 0
        })

    # 3. Save and Output Comparison Table
    if results:
        df = pd.DataFrame(results)

        print("\n" + "="*60)
        print(" MODEL COMPARISON TABLE ".center(60, "="))
        print("="*60)
        print(df.to_markdown(index=False))
        print("="*60)

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = OUTPUTS_DIR / "comparison_table.csv"
        df.to_csv(csv_path, index=False)
        LOG.info(f"Saved comparison results to {csv_path}")

        # Save prometheus metrics endpoint
        metrics_path = OUTPUTS_DIR / "metrics.prom"
        with open(metrics_path, 'w') as f:
            f.write(registry.get_prometheus_metrics())
        LOG.info(f"Saved Prometheus metrics to {metrics_path}")
    else:
        LOG.warning("No models were evaluated")


if __name__ == "__main__":
    main()