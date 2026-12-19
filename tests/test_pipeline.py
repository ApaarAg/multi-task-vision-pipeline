"""
Automated Unit and Integration Tests for Multi-Task Vision Pipeline.
"""

import os
from pathlib import Path
import numpy as np
import pytest
import cv2

from src.config import (
    PROJECT_ROOT,
    CONFIGS_DIR,
    OUTPUTS_DIR,
    get_device,
    get_latest_weights,
    get_data_yaml_path,
)
from src.infer_pipeline import VisionPipeline, validate_path
from src.evaluate import benchmark_speed
import app


def test_config_paths_and_device():
    """Verify config path resolution and device detection."""
    assert PROJECT_ROOT.exists()
    assert CONFIGS_DIR.exists()

    device = get_device()
    assert device in ("0", "cpu")

    detect_weights = get_latest_weights("detect")
    segment_weights = get_latest_weights("segment")
    assert isinstance(detect_weights, str) and len(detect_weights) > 0
    assert isinstance(segment_weights, str) and len(segment_weights) > 0

    data_yaml = get_data_yaml_path()
    assert data_yaml.name == "data.yaml"


def test_vision_pipeline_init():
    """Verify VisionPipeline initializes without error."""
    pipeline = VisionPipeline()
    assert pipeline.detector is not None
    assert pipeline.segmenter is not None


def test_vision_pipeline_inference_numpy():
    """Verify VisionPipeline runs detection, segmentation, and both on a numpy array."""
    pipeline = VisionPipeline()
    dummy_img = np.random.randint(0, 255, (320, 320, 3), dtype=np.uint8)

    # Mode: detect
    det_out = pipeline.run(dummy_img, mode="detect", conf=0.4)
    assert isinstance(det_out, np.ndarray)
    assert det_out.shape == (320, 320, 3)

    # Mode: segment
    seg_out = pipeline.run(dummy_img, mode="segment", conf=0.4)
    assert isinstance(seg_out, np.ndarray)
    assert seg_out.shape == (320, 320, 3)

    # Mode: both
    both_out = pipeline.run(dummy_img, mode="both", conf=0.4)
    assert isinstance(both_out, np.ndarray)
    assert both_out.shape == (320, 320, 3)


def test_vision_pipeline_inference_file(tmp_path):
    """Verify VisionPipeline runs inference on an image file path."""
    pipeline = VisionPipeline()
    test_img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    file_path = tmp_path / "test_input.jpg"
    cv2.imwrite(str(file_path), test_img)

    result = pipeline.run(str(file_path), mode="both", conf=0.4)
    assert isinstance(result, np.ndarray)
    assert result.shape == (200, 200, 3)


def test_benchmark_speed():
    """Verify speed benchmark function runs and returns positive latency in ms."""
    pipeline = VisionPipeline()
    latency_ms = benchmark_speed(pipeline.detector, n_runs=5)
    assert isinstance(latency_ms, float)
    assert latency_ms > 0.0


def test_app_gradio_inference():
    """Verify Gradio app inference handler operates cleanly."""
    # Reset global pipeline to ensure fresh state
    app._pipeline = None

    rgb_img = np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8)
    out_rgb = app.run_inference(rgb_img, mode="both", conf=0.4)
    assert isinstance(out_rgb, np.ndarray)
    assert out_rgb.shape == (150, 150, 3)


def test_validate_path_security():
    """Verify path traversal protection works correctly."""
    # Valid paths
    with pytest.raises(AssertionError):
        # This should fail validation
        validate_path("../../../etc/passwd")

    with pytest.raises(ValueError):
        validate_path("file:///etc/passwd")

    # Test null byte injection
    with pytest.raises(ValueError):
        validate_path("test\x00image.jpg")


def test_vision_pipeline_input_validation():
    """Verify VisionPipeline validates inputs properly."""
    pipeline = VisionPipeline()

    # Test invalid confidence
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8), mode="detect", conf=1.5)

    with pytest.raises(ValueError):
        pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8), mode="detect", conf=-0.1)

    # Test invalid mode
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8), mode="invalid_mode")


def test_vision_pipeline_empty_input():
    """Verify VisionPipeline handles empty inputs gracefully."""
    pipeline = VisionPipeline()

    # Test empty numpy array
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((0, 0, 0), dtype=np.uint8) if False else np.array([]), mode="detect")
