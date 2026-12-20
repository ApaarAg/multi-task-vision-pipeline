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
    validate_path_security,
)
from src.infer_pipeline import VisionPipeline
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
    assert pipeline._mode in ("shared", "dual")
    if pipeline._mode == "shared":
        assert pipeline.model is not None
    else:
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
    model = pipeline.model if pipeline._mode == "shared" else pipeline.detector
    latency_ms = benchmark_speed(model, n_runs=5)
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
    with pytest.raises(ValueError):
        validate_path_security("../../../etc/passwd")

    with pytest.raises(ValueError):
        validate_path_security("file:///etc/passwd")

    # Test null byte injection
    with pytest.raises(ValueError):
        validate_path_security("test\x00image.jpg")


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


def test_fastapi_endpoints(monkeypatch, tmp_path):
    """Verify FastAPI health, metrics, models, prediction, validation, and rate limiting."""
    from fastapi.testclient import TestClient
    import src.api as api_mod

    monkeypatch.setattr(api_mod, "OUTPUTS_DIR", tmp_path)
    api_mod._rate_limit_calls.clear()

    with TestClient(api_mod.app) as client:
        # Root, health, models
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert client.get("/models").status_code == 200

        # Encode a dummy image for prediction endpoints
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", dummy)
        assert ok
        img_bytes = buf.tobytes()

        for endpoint in ["/predict/detect", "/predict/segment", "/predict/both"]:
            resp = client.post(
                endpoint,
                files={"file": ("test.jpg", img_bytes, "image/jpeg")},
                headers={"X-API-Version": "1.2.0"},
            )
            assert resp.status_code == 200, f"{endpoint} failed: {resp.text}"
            payload = resp.json()
            assert payload["status"] == "success"
            assert payload["api_version"] == "1.2.0"

        # File-saving endpoint
        file_resp = client.post(
            "/predict/file/detect",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )
        assert file_resp.status_code == 200
        assert Path(file_resp.json()["result_path"]).exists()

        # Metrics reflect recorded requests
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "vision_api_requests_total" in metrics.text

        # Validation failures
        assert client.post("/predict/invalid", files={"file": ("t.jpg", img_bytes, "image/jpeg")}).status_code == 400
        assert client.post("/predict/detect?conf=1.5", files={"file": ("t.jpg", img_bytes, "image/jpeg")}).status_code == 400
        assert client.post("/predict/detect", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")}).status_code == 400

        # Oversized upload -> 413
        monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 10)
        assert client.post("/predict/detect", files={"file": ("big.jpg", img_bytes, "image/jpeg")}).status_code == 413

        # Rate limiting -> 429
        monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 20 * 1024 * 1024)
        monkeypatch.setattr(api_mod, "RATE_LIMIT_PER_SEC", 1)
        api_mod._rate_limit_calls.clear()
        assert client.post("/predict/detect", files={"file": ("t.jpg", img_bytes, "image/jpeg")}).status_code == 200
        assert client.post("/predict/detect", files={"file": ("t.jpg", img_bytes, "image/jpeg")}).status_code == 429
        api_mod._rate_limit_calls.clear()


def test_dual_mode_pipeline():
    """Verify dual-model mode initializes and runs all three inference modes."""
    pipeline = VisionPipeline(use_shared=False)
    assert pipeline._mode == "dual"
    assert pipeline.detector is not None
    assert pipeline.segmenter is not None

    dummy = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
    for mode in ("detect", "segment", "both"):
        out = pipeline.run(dummy, mode=mode, conf=0.4)
        assert isinstance(out, np.ndarray)
        assert out.shape == (160, 160, 3)


def test_async_batched_pipeline():
    """Verify AsyncBatchedPipeline resolves asyncio futures safely across threads."""
    import asyncio
    from src.async_pipeline import AsyncBatchedPipeline

    async def _run():
        batched = AsyncBatchedPipeline(batch_size=2, max_wait_ms=20.0)
        batched.set_pipeline(VisionPipeline())
        batched.start()
        try:
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            results = await asyncio.gather(
                batched.infer(img, mode="detect", conf=0.4),
                batched.infer(img, mode="segment", conf=0.4),
            )
            assert len(results) == 2
            assert all(r.shape == (100, 100, 3) for r in results)
        finally:
            batched.stop()

    asyncio.run(_run())


def test_model_registry_and_training_validation(monkeypatch, tmp_path):
    """Verify ModelRegistry lifecycle, training parameter validation, and stream checkpoints."""
    from src.evaluate import ModelRegistry
    from src.train_detect import train_detection
    from src.train_segment import train_segmentation
    import src.train_stream as train_stream

    # Registry lifecycle in isolated tmp_path
    monkeypatch.setattr(ModelRegistry, "REGISTRY_FILE", tmp_path / "model_registry.json")
    reg = ModelRegistry()
    reg.register_model("v1", "yolo11n.pt", "yolo11n-seg.pt", "baseline")
    reg.register_model("v2", "yolo11n.pt", "yolo11n-seg.pt", "candidate")
    reg.record_evaluation("v1", {"map50": 0.55, "ms_per_image": 25.0})
    reg.set_active("v1")
    reg.set_active("v2")
    assert reg.get_active() == "v2"
    assert reg.registry["models"]["v1"]["status"] == "deprecated"
    assert "model_accuracy_map50" in reg.get_prometheus_metrics()

    # Training parameter validation
    with pytest.raises(ValueError):
        train_detection(epochs=0)
    with pytest.raises(ValueError):
        train_segmentation(batch_size=0)

    # Stream checkpoint roundtrip
    monkeypatch.setattr(train_stream, "RUNS_DIR", tmp_path)
    assert train_stream.load_checkpoint("detect") == 0
    train_stream.save_checkpoint("detect", 3)
    assert train_stream.load_checkpoint("detect") == 3


def test_gradio_validation():
    """Verify Gradio app handles None and malformed image shapes cleanly."""
    import gradio as gr
    assert app.run_inference(None, mode="both", conf=0.4) is None
    with pytest.raises(gr.Error):
        app.run_inference(np.zeros((10, 10), dtype=np.uint8), mode="both", conf=0.4)
    iface = app.build_interface()
    assert iface is not None
