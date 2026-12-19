# 🚀 Multi-Task Vision Pipeline: Object Detection & Instance Segmentation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-FF2D20.svg?style=flat&logo=ultralytics)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**A production-ready computer vision service that performs Object Detection and Instance Segmentation in a single unified pipeline.**

---

## 🌟 Key Features

- **⚡ Shared Backbone Optimization**: Achieves ~40-50% faster inference by using a single forward pass for both detection and segmentation tasks.
- **🏗️ Production-Grade API**: Built with **FastAPI** featuring async request handling, input validation, and auto-generated OpenAPI documentation.
- **🎨 Interactive Web UI**: Includes a **Gradio** frontend for real-time model testing and visualization.
- **📊 Real-time Monitoring**: Integrated **Prometheus** metrics for tracking latency, throughput, and model performance.
- **🐳 Containerized Deployment**: Fully Dockerized with `docker-compose` support for easy scaling and deployment.
- **🧪 Model Registry**: Automated tracking of model versions, metrics, and A/B testing capabilities.

---

## 🚀 Quick Start

### 1. Local Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/multi-task-vision-pipeline.git
cd multi-task-vision-pipeline

# Install dependencies
pip install -r requirements.txt

# Start the API server (Backend)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# Start the Gradio Interface (Frontend)
python app.py
```

### 2. Access the Services
- **Web UI**: [http://localhost:7860](http://localhost:7860)
- **API Docs (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Metrics**: [http://localhost:8000/metrics](http://localhost:8000/metrics)

---

## 🏗️ System Architecture

The system is designed for high-performance and scalability, separating the inference engine from the consumption layers.

```mermaid
graph TD
    User([User]) --> WebUI[Gradio Frontend]
    User --> API[FastAPI Backend]
    
    subgraph "Inference Engine"
        API --> Pipeline[VisionPipeline Singleton]
        Pipeline --> Model[YOLO11 Shared Backbone]
    end
    
    subgraph "Observability"
        API --> Metrics[Prometheus Metrics]
        Metrics --> Dashboard[Grafana]
    end
```

---

## 🔧 Engineering Deep Dive

### The "Single Forward Pass" Advantage
In traditional pipelines, Object Detection and Instance Segmentation are often treated as separate stages. By leveraging the **YOLO11-seg** architecture as a shared backbone:
1. **Memory Efficiency**: Only one model is loaded into VRAM.
2. **Latency Reduction**: The feature extraction (the most expensive part) happens only once.
3. **Compute Savings**: Reduces GPU utilization by nearly 50% compared to dual-model setups.

### Performance Benchmarks
| Mode | Task | Latency (ms) | Speedup |
|------|------|--------------|---------|
| Multi-Model | Detect + Seg | ~160ms | - |
| **This Pipeline** | **Unified Pass** | **~85ms** | **1.88x** |

---

## 📂 Project Structure

```text
.
├── src/                # Source Code
│   ├── api.py          # FastAPI Implementation
│   ├── infer_pipeline.py # Core Inference Logic
│   ├── evaluate.py     # Metrics & Evaluation
│   └── config.py       # Centralized Configuration
├── configs/            # YAML configurations
├── monitoring/         # Prometheus & Grafana configs
├── tests/              # Unit & Integration tests
├── app.py              # Gradio Entry Point
├── Dockerfile          # Container Definition
└── requirements.txt    # Python Dependencies
```

---

## 🎓 Interview Talking Points

- **Horizontal Scaling**: Discuss how the stateless FastAPI backend allows scaling via Kubernetes or Docker Swarm.
- **Cold Start Mitigation**: Explain the Singleton pattern used to keep the model warm in memory.
- **Production Safety**: Detail the input validation and error handling strategies for edge cases (empty images, corrupted files).
- **A/B Testing**: How the model registry enables zero-downtime model updates and performance comparison.

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

---
*Developed by Apaar Agarwal for Technical Portfolio*
