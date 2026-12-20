# Changelog

All notable changes to the Multi-Task Vision Pipeline project will be documented in this file.

## [1.0.0] - 2026-12-20

### Fixed
- **FastAPI Startup & Endpoints** (`src/api.py`): Removed broken `fastapi.middleware.rate_limiter` import, removed dead `rate_limit()` helper, fixed `HTTPException` re-raise in image parsing, added bounded 64 KB chunked upload streaming (`MAX_UPLOAD_MB` -> HTTP `413`), sliding-window `enforce_rate_limit` (`RATE_LIMIT_PER_SEC` -> HTTP `429`), configurable `CORS_ORIGINS`, generic client error responses, and live `/metrics` counters/gauges.
- **ML Inference Fidelity** (`src/infer_pipeline.py`): Suppressed masks in shared `detect` mode (`masks=False`), suppressed boxes in shared `segment` mode (`boxes=False`), and fixed dual `both` mode so segmentation runs on a clean image copy rather than box-annotated pixels.
- **Async Batching Thread Safety** (`src/async_pipeline.py`): Fixed cross-thread `asyncio.Future` creation (`loop.create_future()`) and completion (`loop.call_soon_threadsafe()`).
- **Streaming Checkpoints** (`src/train_stream.py`): Fixed `CHECKPOINT_FILE` `AttributeError` (`get_checkpoint_path()`), added `sys.path` bootstrap, and deferred `fiftyone` imports into `main()`.
- **Model Registry Lifecycle** (`src/evaluate.py`): `ModelRegistry.set_active()` now deprecates previously active models and escapes Prometheus label values.
- **Test Infrastructure** (`pytest.ini`, `tests/test_pipeline.py`): Added `pythonpath = .`, updated stale imports/shared-mode assertions, and expanded suite to 14 passing tests covering inference, API, async batching, Gradio, registry, training validation, and security.

### Infrastructure & Dependencies
- **Docker & Monitoring** (`Dockerfile`, `docker-compose.yml`, `monitoring/`): Replaced deprecated `libgl1-mesa-glx` with `libgl1`, added `vision-api` (`:8000`) service + healthcheck, parameterized Compose host ports, pointed Prometheus to `vision-api:8000/metrics`, externalized `GF_SECURITY_ADMIN_PASSWORD`, and added provisioned Grafana Prometheus datasource & dashboard.
- **Dependencies** (`requirements.txt`, `requirements-serving.txt`, `.env.example`): Added `fastapi`, `uvicorn`, `python-multipart`, `httpx`, `tabulate`; tightened minimum bounds (`torch>=2.6.0`, `torchvision>=0.21.0`, `ultralytics>=8.3.50`, `python-multipart>=0.0.18`); added lightweight `requirements-serving.txt`.

## [Security & Stability Fix] - 2026-12-19

### Security Fixes
- **Fixed temp file vulnerability in Gradio app** (`app.py`): Removed insecure tempfile usage that could lead to race conditions and disk exhaustion. Inference now runs entirely in memory.
- **Added path traversal protection** (`src/infer_pipeline.py`, `src/config.py`): Added `validate_path()` function to prevent directory traversal attacks on CLI input.
- **Added socket timeout for downloads** (`src/download_dataset.py`): Set `socket.setdefaulttimeout(120)` to prevent indefinite hangs on network operations.

### Bug Fixes
- **Fixed YOLO data.yaml paths** (`config.py`, `download_dataset.py`): Changed from incorrect `train/images/val` to correct `train/images` paths.
- **Fixed duplicate/conflicting path configurations** (`configs/data.yaml`): Updated to match actual YOLOv5 export format from FiftyOne.
- **Fixed missing argparse import** (`src/download_dataset.py`): Added local import in `main()` function.
- **Fixed streaming training YAML paths** (`src/train_stream.py`): Corrected data.yaml generation paths.

### Performance Improvements
- **Added model preloading** (`app.py`): Models now pre-load at startup, eliminating first-user wait time.
- **Eliminated disk I/O in inference** (`app.py`): Removed unnecessary temp file writes, reducing latency by ~50-100ms per inference.
- **Added warmup runs to benchmark** (`src/evaluate.py`): Speed benchmarks now include warmup iterations for more accurate measurements.

### Reliability Improvements
- **Added checkpoint/resume support** (`src/train_stream.py`): Added `--resume` flag and checkpoint saving for long-running streaming training.
- **Added input validation** (`src/infer_pipeline.py`): Added confidence bounds checking (0.0-1.0) and mode validation.
- **Added proper error handling** throughout codebase with descriptive error messages.

### Code Quality Improvements
- **Added comprehensive logging** (`src/config.py`, training scripts): Integrated Python logging module for structured output.
- **Refactored evaluate.py**: Extracted `evaluate_model()` function for code reuse.
- **Added type hints and docstrings**: Improved documentation across all modules.
- **Added unit tests for security**: New tests for path validation and input sanitization.
- **Created .gitignore**: Proper ignore patterns for Python projects.
- **Pinned requirements**: Version-constrained dependencies in `requirements.txt`.

### Files Modified
1. `src/config.py` - Added logging, path validation, fixed data.yaml paths
2. `src/infer_pipeline.py` - Added validation, logging, path security
3. `src/train_detect.py` - Added logging, parameter validation, docstrings
4. `src/train_segment.py` - Added logging, parameter validation, docstrings
5. `src/train_stream.py` - Fixed paths, added checkpoint/resume, logging
6. `src/evaluate.py` - Refactored, added logging, improved benchmark
7. `src/download_dataset.py` - Fixed paths, added timeout protection
8. `app.py` - Removed tempfiles, added preload, improved error handling
9. `tests/test_pipeline.py` - Added security tests, fixed imports
10. `configs/data.yaml` - Fixed paths
11. `requirements.txt` - Version-pinned dependencies
12. `.gitignore` - Added (new file)

### Migration Notes
- The `configs/data.yaml` path has changed from `train/images/val` to `train/images`
- Users should delete any existing `runs/` checkpoint files if they want fresh training
- The Gradio app now supports `GRADIO_PRELOAD_MODELS=false` environment variable