# Multi-Task Vision Pipeline

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics%20%E2%89%A58.3.50-00FFFF?logo=ultralytics&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Gradio](https://img.shields.io/badge/Gradio-%E2%89%A54.44.0-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

A unified computer vision pipeline built on **Ultralytics YOLO11** and **PyTorch** for **Object Detection**, **Instance Segmentation**, and **Joint Multi-Task Inference**. It includes a shared-backbone inference engine, an in-memory **Gradio** web application, a **FastAPI** microservice, a disk-bounded **FiftyOne COCO streaming trainer**, an A/B **Model Registry** with **Prometheus** metrics, and a **Docker Compose** observability stack.

---

## Table of Contents

- [Visual Showcase](#visual-showcase)
- [System Architecture](#system-architecture)
- [Core Workflows & Flowcharts](#core-workflows--flowcharts)
  - [1. ML Inference Workflow](#1-ml-inference-workflow)
  - [2. Training & Evaluation Workflow](#2-training--evaluation-workflow)
  - [3. Docker & Monitoring Architecture](#3-docker--monitoring-architecture)
- [Key Capabilities](#key-capabilities)
- [Project Structure](#project-structure)
- [Installation & Environment Setup](#installation--environment-setup)
- [Configuration Reference](#configuration-reference)
- [Usage](#usage)
  - [1. Gradio Interactive Web UI](#1-gradio-interactive-web-ui)
  - [2. CLI Inference Pipeline](#2-cli-inference-pipeline)
  - [3. FastAPI REST Microservice](#3-fastapi-rest-microservice)
  - [4. Dataset Preparation](#4-dataset-preparation)
  - [5. Model Training & Streaming](#5-model-training--streaming)
  - [6. Evaluation, Benchmarking & Model Registry](#6-evaluation-benchmarking--model-registry)
- [Containerization & Monitoring](#containerization--monitoring)
- [Security & Reliability Controls](#security--reliability-controls)
- [Testing](#testing)
- [Known Limitations](#known-limitations)

---

## Visual Showcase

### Gradio Interactive Interface (`app.py`)

![Gradio Interface](assets/gradio_ui.png)

### Inference Results (`VisionPipeline` on COCO Validation Sample)

| Object Detection (`mode="detect"`) | Instance Segmentation (`mode="segment"`) | Joint Multi-Task (`mode="both"`) |
| :---: | :---: | :---: |
| ![Detection Result](assets/detection_result.jpg) | ![Segmentation Result](assets/segmentation_result.jpg) | ![Joint Inference Result](assets/joint_inference_result.jpg) |

### Grafana Observability Dashboard (`:3000`)

![Grafana Dashboard](assets/grafana_dashboard.png)

---

## System Architecture

The codebase separates **serving interfaces**, **unified inference**, **training/data pipelines**, and **evaluation/observability** around a central configuration module (`src/config.py`).

```mermaid
flowchart TB
    subgraph Clients["Serving & Entry Points"]
        UI["Gradio Web UI<br/>(app.py :7860)"]
        API["FastAPI REST API<br/>(src/api.py :8000)"]
        CLI["CLI Runner<br/>(src/infer_pipeline.py)"]
    end

    subgraph Inference["Inference Engine"]
        SEC["validate_path_security()<br/>& Input Validation"]
        VP["VisionPipeline Singleton<br/>(src/infer_pipeline.py)"]
        BATCH["AsyncBatchedPipeline<br/>(src/async_pipeline.py)"]
        SHARED["Shared Backbone<br/>yolo11n-seg.pt<br/>(Single Forward Pass)"]
        DUAL["Dual-Model Fallback<br/>yolo11n.pt + yolo11n-seg.pt"]
    end

    subgraph DataTrain["Data & Training Pipelines"]
        DL["COCO Subset Downloader<br/>(src/download_dataset.py)"]
        TD["Detection Trainer<br/>(src/train_detect.py)"]
        TS["Segmentation Trainer<br/>(src/train_segment.py)"]
        STR["Streaming Shard Trainer<br/>(src/train_stream.py)"]
        FO["FiftyOne Zoo<br/>(COCO 2017)"]
    end

    subgraph EvalObs["Evaluation & Observability"]
        EVAL["Evaluator & Benchmarker<br/>(src/evaluate.py)"]
        REG["ModelRegistry<br/>(outputs/model_registry.json)"]
        CSV["outputs/comparison_table.csv"]
        PROM["Prometheus<br/>(monitoring/prometheus.yml :9090)"]
        GRAF["Grafana<br/>(:3000)"]
    end

    UI --> VP
    API --> VP
    CLI --> SEC --> VP
    BATCH -. "queue & batch" .-> VP

    VP -- "use_shared=True &<br/>yolo11n-seg.pt exists" --> SHARED
    VP -- "use_shared=False or<br/>custom weights" --> DUAL

    FO --> DL --> TD & TS
    FO --> STR
    TD & TS & STR --> |"runs/{task}/outputs/"| VP

    VP --> EVAL
    EVAL --> CSV
    EVAL --> REG
    REG --> |"GET /metrics &<br/>outputs/metrics.prom"| PROM --> GRAF
```

---

## Core Workflows & Flowcharts

### 1. ML Inference Workflow

`VisionPipeline` (`src/infer_pipeline.py`) automatically selects between a **single-pass shared backbone** (`yolo11n-seg.pt`, which exposes both bounding-box and instance-mask heads) and a **dual-model** configuration resolved via `get_latest_weights()` in `src/config.py`.

```mermaid
flowchart TD
    Start(["VisionPipeline(detect_weights, segment_weights, use_shared=True)"]) --> CheckShared{"use_shared AND<br/>PROJECT_ROOT/yolo11n-seg.pt exists?"}

    CheckShared -- Yes --> SharedMode["Mode: shared<br/>Load single YOLO('yolo11n-seg.pt')"]
    CheckShared -- No --> DualMode["Mode: dual<br/>Resolve detect & segment weights"]

    DualMode --> WeightSearch["get_latest_weights(task):<br/>1. runs/{task}/outputs/*_{task}_run*/weights/last.pt<br/>2. .../weights/best.pt<br/>3. PROJECT_ROOT/yolo11n[-seg].pt<br/>4. src/yolo11n[-seg].pt<br/>5. Ultralytics auto-download"]

    SharedMode --> Validate["Validate conf in [0.0, 1.0]<br/>& mode in {detect, segment, both}"]
    WeightSearch --> Validate

    Validate --> LoadImg["Load image:<br/>str/Path via cv2.imread()<br/>or copy np.ndarray (BGR)"]
    LoadImg --> ModeSwitch{"mode?"}

    ModeSwitch -- "detect" --> RunDet["Shared: plot(masks=False)<br/>Dual: detector.predict()"]
    ModeSwitch -- "segment" --> RunSeg["Shared: plot(boxes=False)<br/>Dual: segmenter.predict()"]
    ModeSwitch -- "both" --> BothCheck{"self._mode == 'shared'?"}

    BothCheck -- Yes --> SinglePass["Single forward pass<br/>result.plot() draws boxes + masks"]
    BothCheck -- No --> TwoPass["Dual clean-input pass:<br/>detect(img) + segment(orig_img) -> composite"]

    RunDet & RunSeg & SinglePass & TwoPass --> Return(["Return annotated BGR np.ndarray"])
```

### 2. Training & Evaluation Workflow

Both standard subset fine-tuning (`train_detect.py`, `train_segment.py`) and disk-bounded COCO streaming (`train_stream.py`) feed into `evaluate.py` and `ModelRegistry`.

```mermaid
flowchart LR
    FO["COCO 2017 Zoo<br/>(FiftyOne)"] --> DL["download_dataset.py<br/>-> data/coco_subset + configs/data.yaml"]
    DL --> TD["train_detect.py<br/>(YOLO11n detect)"]
    DL --> TS["train_segment.py<br/>(YOLO11n-seg)"]
    FO --> STR["train_stream.py<br/>Sharded + checkpoint.json (--resume)"]

    TD & TS & STR --> WEIGHTS["runs/{task}/outputs/.../weights/{last,best}.pt"]
    WEIGHTS --> EVAL["evaluate.py<br/>benchmark_speed() + model.val()"]
    EVAL --> CSV["outputs/comparison_table.csv"]
    EVAL --> REG["ModelRegistry<br/>outputs/model_registry.json"]
    REG --> PROM_FILE["outputs/metrics.prom &<br/>FastAPI GET /metrics"]
```

### 3. Docker & Monitoring Architecture

`docker-compose.yml` orchestrates four services over an internal bridge network with provisioned Prometheus scraping and Grafana dashboards.

```mermaid
flowchart LR
    USER["User / Client"] -->|"HTTP :7860"| UI["vision-pipeline<br/>(Gradio UI - app.py)"]
    USER -->|"HTTP :8000"| API["vision-api<br/>(FastAPI - uvicorn src.api:app)"]
    USER -->|"HTTP :3000"| GRAF["grafana<br/>(Provisioned Dashboard)"]
    USER -->|"HTTP :9090"| PROM["prometheus<br/>(Time-Series DB)"]

    PROM -->|"Scrape /metrics every 10s"| API
    GRAF -->|"Datasource: http://prometheus:9090"| PROM
    API -.->|"Healthcheck: GET /health"| API
```

---

## Key Capabilities

- **Unified Multi-Task Inference (`src/infer_pipeline.py`)**: Supports `detect`, `segment`, and `both` modes on file paths, `Path` objects, or in-memory BGR `numpy` arrays.
- **Shared Backbone Optimization**: When `yolo11n-seg.pt` is present and `use_shared=True`, `both` mode executes in a single forward pass rather than invoking separate detection and segmentation models.
- **Zero-Tempfile Gradio App (`app.py`)**: Preloads and warms up the `VisionPipeline` singleton at startup and processes uploaded RGB images strictly in memory.
- **FastAPI Microservice (`src/api.py`)**: Exposes `/predict/{mode}` (base64 JSON response), `/predict/file/{mode}` (saved image path), `/health`, `/models`, and `/metrics`.
- **Async Request Batching (`src/async_pipeline.py`)**: Provides `AsyncBatchedPipeline` with a background worker thread, configurable `batch_size` (default `4`), and `max_wait_ms` (default `50.0` ms) returning `asyncio.Future` results.
- **Standard & Streaming Training**:
  - `src/train_detect.py` & `src/train_segment.py` for local fine-tuning on `configs/data.yaml`.
  - `src/train_stream.py` for sharded COCO 2017 training with `--classes`, `--limit-shards`, and `--resume`.
- **Evaluation & Model Registry (`src/evaluate.py`)**: Benchmarks inference latency (`warmup=5`, `n_runs=30` on `640x640` inputs), runs Ultralytics validation (`mAP50`, `mAP50-95`, `mask_mAP50-95`), writes `outputs/comparison_table.csv` and `outputs/metrics.prom`, and tracks model versions in `outputs/model_registry.json`.

---

## Project Structure

```text
Multi-Task Vision Pipeline/
├── app.py                      # Gradio web UI with startup preload & in-memory inference
├── assets/                     # Genuine Gradio, Grafana, and inference output screenshots
├── configs/
│   └── data.yaml               # YOLO dataset config (7 COCO subset classes)
├── data/
│   └── coco_subset/            # Local COCO subset in YOLOv5 train/val layout
├── monitoring/
│   ├── prometheus.yml          # Prometheus scrape config (15s global, 10s target)
│   └── grafana/                # Provisioned Prometheus datasource & Vision Pipeline dashboard
├── outputs/
│   └── comparison_table.csv    # Latest benchmark & validation comparison table
├── src/
│   ├── api.py                  # FastAPI REST service & Prometheus /metrics endpoint
│   ├── async_pipeline.py       # AsyncBatchedPipeline request-queue worker
│   ├── config.py               # Path resolution, logging, device detection, security
│   ├── download_dataset.py     # FiftyOne COCO 2017 subset downloader & YOLO exporter
│   ├── evaluate.py             # Speed benchmarker, validator, ModelRegistry
│   ├── infer_pipeline.py       # VisionPipeline (shared/dual) & CLI entry point
│   ├── train_detect.py         # YOLO11 detection fine-tuning script
│   ├── train_segment.py        # YOLO11 instance segmentation fine-tuning script
│   └── train_stream.py         # Disk-bounded sharded COCO streaming trainer
├── tests/
│   └── test_pipeline.py        # Pytest suite (config, pipeline, speed, Gradio, security)
├── .env.example                # Sample environment variable overrides
├── CHANGELOG.md                # Security, bugfix, and performance changelog
├── docker-compose.yml          # Multi-service stack (app, Prometheus, Grafana)
├── Dockerfile                  # Python 3.11-slim container for Gradio app
├── pytest.ini                  # Pytest discovery & verbosity config
├── requirements.txt            # Core pinned dependencies
├── yolo11n.pt                  # Pretrained YOLO11n detection weights
└── yolo11n-seg.pt              # Pretrained YOLO11n-seg weights
```

---

## Installation & Environment Setup

### Prerequisites

- **Python**: 3.11 recommended (verified in `Dockerfile`); Python 3.14 also verified locally
- **Hardware**: NVIDIA GPU with CUDA (auto-detected as device `"0"`) or CPU (`"cpu"`)
- **Optional**: Docker & Docker Compose for containerized deployment

### Local Setup

```bash
git clone https://github.com/ApaarAg/Multi-Task-Vision-Pipeline.git
cd Multi-Task-Vision-Pipeline

# Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# Install all dependencies (serving + training + testing)
pip install -r requirements.txt

# Or install lightweight serving-only dependencies:
# pip install -r requirements-serving.txt
```

Copy `.env.example` to `.env` if you want to customize defaults:

```bash
cp .env.example .env
```

---

## Configuration Reference

Environment variables read across `src/config.py`, `app.py`, `src/api.py`, and `.env.example`:

| Variable | Default | Used In | Description |
| :--- | :--- | :--- | :--- |
| `LOG_LEVEL` / `LOGGING_LEVEL` | `INFO` | `src/config.py` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `GRADIO_SERVER_NAME` | `0.0.0.0` | `app.py` | Bind host for Gradio server |
| `GRADIO_SERVER_PORT` | `7860` | `app.py` | Bind port for Gradio server |
| `GRADIO_SHARE` | `False` | `app.py` | Enable public Gradio share tunnel (`true`/`1`/`yes`) |
| `GRADIO_PRELOAD_MODELS` | `true` | `app.py` | Preload and warm up `VisionPipeline` on startup |
| `API_HOST` | `0.0.0.0` | `src/api.py` | Bind host for Uvicorn FastAPI server |
| `API_PORT` | `8000` | `src/api.py` | Bind port for Uvicorn FastAPI server |
| `API_RELOAD` | `false` | `src/api.py` | Enable Uvicorn auto-reload |
| `RATE_LIMIT_PER_SEC` | `20` | `src/api.py` | Sliding-window max prediction requests/sec |
| `MAX_UPLOAD_MB` | `20` | `src/api.py` | Maximum accepted image upload size in MB |
| `CORS_ORIGINS` | `*` | `src/api.py` | Comma-separated allowed CORS origins (`allow_credentials=False` when `*`) |
| `PROMETHEUS_PORT` | `9090` | `docker-compose.yml` | Host port mapped to Prometheus `:9090` |
| `GRAFANA_PORT` | `3000` | `docker-compose.yml` | Host port mapped to Grafana `:3000` |
| `GF_SECURITY_ADMIN_PASSWORD` | `changeme` | `docker-compose.yml` | Grafana admin password (override in `.env`) |

---

## Usage

### 1. Gradio Interactive Web UI

```bash
python app.py
```

Open `http://localhost:7860` to upload images, switch between `detect`, `segment`, and `both` modes, and adjust the confidence threshold (`0.05`–`0.95`, default `0.40`).

### 2. CLI Inference Pipeline

```bash
# Run combined detection + segmentation (default)
python src/infer_pipeline.py --image path/to/image.jpg --mode both --conf 0.4

# Run detection only with custom output path
python src/infer_pipeline.py --image path/to/image.jpg --mode detect --conf 0.5 --out outputs/det_result.jpg

# Run segmentation only
python src/infer_pipeline.py --image path/to/image.jpg --mode segment
```

### 3. FastAPI REST Microservice

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | HTML overview of available endpoints |
| `GET` | `/health` | Service health, compute device, model status, timestamp |
| `GET` | `/metrics` | Prometheus-formatted accuracy and latency gauges |
| `GET` | `/models` | Active model version and registered model metadata |
| `POST` | `/predict/{mode}` | Inference (`detect`, `segment`, `both`); returns JSON with base64 JPEG |
| `POST` | `/predict/file/{mode}` | Inference (`detect`, `segment`, `both`); saves JPEG to `outputs/` |

Example request:

```bash
curl -X POST "http://localhost:8000/predict/both?conf=0.4" \
  -F "file=@test.jpg"
```

### 4. Dataset Preparation

Downloads up to `--samples` images from the COCO 2017 validation split for 7 classes (`person`, `car`, `dog`, `cat`, `bicycle`, `bus`, `traffic light`), converts segmentations to polygons, creates an 80/20 train/val split, and writes `configs/data.yaml`:

```bash
python src/download_dataset.py --samples 200
```

### 5. Model Training & Streaming

**Standard Fine-Tuning** (uses `configs/data.yaml` and saves to `runs/{task}/outputs/`):

```bash
# Object Detection
python src/train_detect.py --epochs 10 --batch-size 16 --imgsz 640

# Instance Segmentation
python src/train_segment.py --epochs 10 --batch-size 16 --imgsz 640
```

**Disk-Bounded Streaming Training** (streams COCO 2017 `train` split in shards):

```bash
# Stream segmentation training on 2 shards of 5,000 images filtered by class
python src/train_stream.py \
  --task segment \
  --shard-size 5000 \
  --epochs 3 \
  --batch-size 16 \
  --limit-shards 2 \
  --classes "person,car"
```

### 6. Evaluation, Benchmarking & Model Registry

Runs speed benchmarking (`30` runs after `5` warmup runs on `640x640` inputs) and dataset validation, saving `outputs/comparison_table.csv` and `outputs/metrics.prom`:

```bash
python src/evaluate.py
```

Recorded results in `outputs/comparison_table.csv`:

| Model | Task | mAP50 | mAP50-95 | Mask mAP50-95 | Latency (ms/image) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `YOLO11n-detect` | `detection` | `0.1899` | `0.1338` | `N/A` | `15.4` |
| `YOLO11n-seg` | `segmentation` | `0.0` | `0.0` | `0.0` | `18.99` |

---

## Containerization & Monitoring

Build and launch the full stack (Gradio UI + FastAPI REST API + Prometheus + Grafana with provisioned dashboard):

```bash
docker compose up --build -d
```

| Service | Container Name | Port | Purpose |
| :--- | :--- | :---: | :--- |
| `vision-pipeline` | `vision-pipeline-app` | `7860` | Gradio inference UI (`2G` memory limit) |
| `vision-api` | `vision-pipeline-api` | `8000` | FastAPI REST API + `/metrics` + `/health` |
| `prometheus` | `vision-pipeline-prometheus` | `9090` | Scrapes `vision-api:8000/metrics` every `10s` (`monitoring/prometheus.yml`) |
| `grafana` | `vision-pipeline-grafana` | `3000` | Provisioned Prometheus datasource & Vision Pipeline dashboard (`GF_SECURITY_ADMIN_PASSWORD`) |

---

## Security & Reliability Controls

- **Trusted-Network Deployment Assumption**: Gradio (`:7860`), FastAPI (`:8000`), Prometheus (`:9090`), and Grafana (`:3000`) serve plain HTTP without built-in API key/OAuth authentication. Deploy on a trusted local/internal network, or place services behind an authenticating TLS-terminating reverse proxy (e.g., Nginx/Traefik/Caddy) with `CORS_ORIGINS` restricted to explicit domains before exposing externally.
- **Path Traversal & URI Protection**: `validate_path_security()` in `src/config.py` rejects `../`, `..\`, URI schemes (`://`), and null bytes (`\0`) on CLI input/output paths.
- **In-Memory Web Inference**: `app.py` converts uploaded RGB `numpy` arrays to BGR in memory without creating temporary files on disk.
- **API Upload & Rate Guardrails**: `src/api.py` streams uploads in 64 KB chunks up to `MAX_UPLOAD_MB` (`413` on oversized uploads), enforces sliding-window `RATE_LIMIT_PER_SEC` (`429` on burst limit), and returns generic client error messages without leaking internal tracebacks.
- **Network Timeouts**: `src/download_dataset.py` enforces a `120s` socket timeout; `src/train_stream.py` enforces a `15s` socket timeout and patches FiftyOne's downloader to skip failed image URLs cleanly.
- **Strict Input Validation**: `VisionPipeline.run()` and FastAPI endpoints validate `mode in ("detect", "segment", "both")`, `0.0 <= conf <= 1.0`, and non-empty image arrays; training scripts validate `epochs >= 1`, `batch_size >= 1`, and `imgsz >= 32`.

---

## Testing

Pytest configuration is defined in `pytest.ini` (`pythonpath = .`, `testpaths = tests`, `addopts = -v`).

```bash
pytest
```

The test suite in `tests/test_pipeline.py` covers:
- Configuration path resolution and CUDA/CPU device detection
- `VisionPipeline` initialization and inference across all 3 modes in both shared-backbone and dual-model modes
- Speed benchmarking (`benchmark_speed`) and `ModelRegistry` lifecycle
- `AsyncBatchedPipeline` cross-thread asyncio future resolution
- Gradio `app.run_inference` handler and error validation
- FastAPI `/`, `/health`, `/models`, `/metrics`, `/predict/{mode}`, `/predict/file/{mode}`, `400`/`413`/`429` validation
- Path traversal, URI scheme, and null-byte rejection
- Training parameter validation and streaming checkpoint roundtrip

---

## Known Limitations

1. **`AsyncBatchedPipeline` Integration**: `src/async_pipeline.py` is tested standalone for cross-thread async batching, while `src/api.py` calls `VisionPipeline.run()` directly for low-overhead single-image requests.
2. **Seg Model Historical CSV**: In `outputs/comparison_table.csv`, `YOLO11n-seg` recorded `0.0` mAP on an earlier `configs/data.yaml` run; re-run `python src/evaluate.py` after dataset export to refresh metrics.
3. **Production Security Hardening**: Rate limiting is in-memory per worker, containers run as `root`, and built-in TLS/API authentication is deferred to an external reverse proxy.
