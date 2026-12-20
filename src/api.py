"""
Production FastAPI Backend for Multi-Task Vision Pipeline.
Demonstrates clean architecture, scalability, and production readiness.

Key System Design Optimization:
- Stateless microservice with async request handling
- Health check endpoints for monitoring
- Prometheus metrics export
- Rate limiting and security middleware
- Model versioning via headers

Usage for interviews:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import time
import asyncio
from functools import lru_cache
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
from datetime import datetime

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Request, Response, Depends
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.status import HTTP_429_TOO_MANY_REQUESTS
import uvicorn

from src.config import get_device, get_latest_weights, OUTPUTS_DIR, LOG
from src.infer_pipeline import VisionPipeline
from src.evaluate import get_registry


# Global variables (managed carefully for FastAPI)
_inference_pipeline = None
_request_counter = 0
_rate_limit_calls: list[float] = []
_api_metrics: Dict[str, Any] = {
    "requests_total": {"detect": 0, "segment": 0, "both": 0},
    "errors_total": 0,
    "last_latency_ms": 0.0,
}

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
RATE_LIMIT_PER_SEC = int(os.getenv("RATE_LIMIT_PER_SEC", "20"))


async def enforce_rate_limit():
    """FastAPI dependency enforcing an in-memory sliding-window rate limit."""
    now = time.time()
    while _rate_limit_calls and _rate_limit_calls[0] < now - 1.0:
        _rate_limit_calls.pop(0)
    if len(_rate_limit_calls) >= RATE_LIMIT_PER_SEC:
        raise HTTPException(
            status_code=HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
        )
    _rate_limit_calls.append(now)


def get_pipeline() -> VisionPipeline:
    """Get or create the global inference pipeline singleton."""
    global _inference_pipeline
    if _inference_pipeline is None:
        LOG.info("Initializing inference pipeline...")
        _inference_pipeline = VisionPipeline()
        LOG.info("Pipeline initialized successfully")
    return _inference_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle - startup/shutdown hooks."""
    LOG.info("FastAPI Vision Pipeline starting up...")

    # Initialize pipeline on startup
    global _inference_pipeline
    _inference_pipeline = VisionPipeline()

    yield

    # Cleanup on shutdown
    LOG.info("FastAPI Vision Pipeline shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Multi-Task Vision Pipeline API",
    description="""
    Production-ready computer vision API combining object detection + instance segmentation.

    Key Features:
    - Unified detection + segmentation inference
    - Asynchronous request handling
    - Model versioning (via X-API-Version header)
    - Prometheus metrics export
    - Rate limiting

    Example Usage:
    ```bash
    # Detect objects
    curl -X POST "http://localhost:8000/predict/detect" \\
         -F "image=@test.jpg"

    # Segment objects
    curl -X POST "http://localhost:8000/predict/segment" \\
         -F "image=@test.jpg"
    ```
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# CORS Middleware - configure via CORS_ORIGINS env var
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


async def _read_upload_bounded(file: UploadFile) -> np.ndarray:
    """Stream upload in chunks up to MAX_UPLOAD_BYTES and decode BGR image."""
    chunks = []
    total = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max allowed is {MAX_UPLOAD_BYTES} bytes."
            )
        chunks.append(chunk)
    contents = b"".join(chunks)
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return img


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with API info."""
    return """
    <html>
        <head><title>Multi-Task Vision Pipeline API</title></head>
        <body>
            <h1>🤖 Multi-Task Vision Pipeline</h1>
            <p>Object Detection + Instance Segmentation API</p>
            <h2>Endpoints</h2>
            <ul>
                <li><code>POST /predict/detect</code> - Object detection</li>
                <li><code>POST /predict/segment</code> - Instance segmentation</li>
                <li><code>POST /predict/both</code> - Combined detection + segmentation</li>
                <li><code>GET /health</code> - Health check</li>
                <li><code>GET /metrics</code> - Prometheus metrics</li>
                <li><code>GET /models</code> - List active model</li>
            </ul>
        </body>
    </html>
    """


@app.get("/health")
async def health_check():
    """Health check endpoint for Kubernetes/Load balancer probes."""
    pipeline = get_pipeline()
    device = get_device()

    return {
        "status": "healthy",
        "device": device,
        "model_loaded": pipeline is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus metrics endpoint."""
    registry = get_registry()
    lines = [
        "# HELP vision_api_requests_total Total inference requests by mode",
        "# TYPE vision_api_requests_total counter",
    ]
    for mode_name, count in _api_metrics["requests_total"].items():
        lines.append(f'vision_api_requests_total{{mode="{mode_name}"}} {count}')
    lines.extend([
        "# HELP vision_api_errors_total Total failed API requests",
        "# TYPE vision_api_errors_total counter",
        f'vision_api_errors_total {_api_metrics["errors_total"]}',
        "# HELP vision_api_last_latency_ms Most recent inference latency in ms",
        "# TYPE vision_api_last_latency_ms gauge",
        f'vision_api_last_latency_ms {_api_metrics["last_latency_ms"]}',
    ])
    registry_metrics = registry.get_prometheus_metrics()
    if registry_metrics:
        lines.append(registry_metrics)
    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4",
    )


@app.get("/models")
async def list_models(x_api_version: Optional[str] = Header(None)):
    """List active model information."""
    registry = get_registry()
    active = registry.get_active()

    return {
        "active_model": active,
        "all_models": list(registry.registry.get("models", {}).keys()),
        "model_details": registry.registry.get("models", {})
    }


@app.post("/predict/{mode}", dependencies=[Depends(enforce_rate_limit)])
async def predict(
    mode: str,
    file: UploadFile = File(...),
    conf: float = 0.4,
    x_api_version: Optional[str] = Header(None)
):
    """
    Run object detection and/or segmentation on uploaded image.

    Query Parameters:
    - mode: "detect", "segment", or "both"
    - conf: Confidence threshold (0.0 to 1.0)

    Headers:
    - X-API-Version: Optional model version identifier
    """
    global _request_counter
    _request_counter += 1
    request_id = f"req_{_request_counter}"

    # Validate mode
    if mode not in ["detect", "segment", "both"]:
        _api_metrics["errors_total"] += 1
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode: {mode}. Must be 'detect', 'segment', or 'both'"
        )

    # Validate confidence
    if not 0.0 <= conf <= 1.0:
        _api_metrics["errors_total"] += 1
        raise HTTPException(
            status_code=400,
            detail=f"Invalid confidence: {conf}. Must be between 0.0 and 1.0"
        )

    # Read image file with bounded streaming
    try:
        img = await _read_upload_bounded(file)
    except HTTPException:
        _api_metrics["errors_total"] += 1
        raise
    except Exception as e:
        _api_metrics["errors_total"] += 1
        LOG.error(f"Request {request_id}: Failed to parse image: {e}")
        raise HTTPException(status_code=400, detail="Failed to parse image")

    # Run inference
    start_time = time.time()
    try:
        pipeline = get_pipeline()
        result_img = pipeline.run(img, mode=mode, conf=conf)

        # Encode result as base64
        _, buffer = cv2.imencode('.jpg', result_img)
        import base64
        img_base64 = base64.b64encode(buffer.tobytes()).decode()

        latency = round((time.time() - start_time) * 1000, 2)  # ms
        _api_metrics["requests_total"][mode] += 1
        _api_metrics["last_latency_ms"] = latency

        return {
            "request_id": request_id,
            "api_version": x_api_version or "1.0.0",
            "mode": mode,
            "confidence": conf,
            "latency_ms": latency,
            "device": get_device(),
            "result_image": f"data:image/jpeg;base64,{img_base64}",
            "status": "success",
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        _api_metrics["errors_total"] += 1
        LOG.error(f"Request {request_id}: Inference failed: {e}")
        raise HTTPException(status_code=500, detail="Inference failed")


@app.post("/predict/file/{mode}", dependencies=[Depends(enforce_rate_limit)])
async def predict_file(
    mode: str,
    file: UploadFile = File(...),
    conf: float = 0.4
):
    """Alternative endpoint that saves result to file instead of returning base64."""
    global _request_counter
    _request_counter += 1
    request_id = f"req_{_request_counter}"

    # Validate mode
    if mode not in ["detect", "segment", "both"]:
        _api_metrics["errors_total"] += 1
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")

    if not 0.0 <= conf <= 1.0:
        _api_metrics["errors_total"] += 1
        raise HTTPException(status_code=400, detail=f"Invalid confidence: {conf}")

    # Read image with bounded streaming
    try:
        img = await _read_upload_bounded(file)
    except HTTPException:
        _api_metrics["errors_total"] += 1
        raise
    except Exception as e:
        _api_metrics["errors_total"] += 1
        LOG.error(f"Request {request_id}: Failed to parse image: {e}")
        raise HTTPException(status_code=400, detail="Failed to parse image")

    # Run inference
    start_time = time.time()
    try:
        pipeline = get_pipeline()
        result_img = pipeline.run(img, mode=mode, conf=conf)

        # Save result
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = OUTPUTS_DIR / f"result_{timestamp}_{request_id}.jpg"
        cv2.imwrite(str(result_path), result_img)

        _api_metrics["requests_total"][mode] += 1
        _api_metrics["last_latency_ms"] = round((time.time() - start_time) * 1000, 2)

        return {
            "request_id": request_id,
            "mode": mode,
            "result_path": str(result_path),
            "status": "saved"
        }
    except Exception as e:
        _api_metrics["errors_total"] += 1
        LOG.error(f"Request {request_id}: Inference failed: {e}")
        raise HTTPException(status_code=500, detail="Inference failed")


if __name__ == "__main__":
    # Run with: uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
    LOG.info("Starting Vision Pipeline API server...")
    uvicorn.run(
        "src.api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("API_RELOAD", "false").lower() == "true"
    )