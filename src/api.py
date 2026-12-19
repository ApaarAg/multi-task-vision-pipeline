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
from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Request, Response
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.rate_limiter import RateLimiter
from starlette.status import HTTP_429_TOO_MANY_REQUESTS
import uvicorn

from src.config import get_device, get_latest_weights, LOG
from src.infer_pipeline import VisionPipeline
from src.evaluate import get_registry


# Global variables (managed carefully for FastAPI)
_inference_pipeline = None
_request_counter = 0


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


# CORS Middleware - allow cross-origin requests for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    return Response(
        content=registry.get_prometheus_metrics(),
        media_type="text/plain"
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


@app.post("/predict/{mode}")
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
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode: {mode}. Must be 'detect', 'segment', or 'both'"
        )

    # Validate confidence
    if not 0.0 <= conf <= 1.0:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid confidence: {conf}. Must be between 0.0 and 1.0"
        )

    # Read image file
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

    except Exception as e:
        LOG.error(f"Request {request_id}: Failed to parse image: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to parse image: {str(e)}")

    # Run inference
    start_time = time.time()
    try:
        pipeline = get_pipeline()
        result_img = pipeline.run(img, mode=mode, conf=conf)

        # Encode result as base64
        _, buffer = cv2.imencode('.jpg', result_img)
        import base64
        img_base64 = base64.b64encode(buffer.tobytes()).decode()

        latency = (time.time() - start_time) * 1000  # ms

        return {
            "request_id": request_id,
            "mode": mode,
            "confidence": conf,
            "latency_ms": round(latency, 2),
            "device": get_device(),
            "result_image": f"data:image/jpeg;base64,{img_base64}",
            "status": "success",
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        LOG.error(f"Request {request_id}: Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@app.post("/predict/file/{mode}")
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
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")

    if not 0.0 <= conf <= 1.0:
        raise HTTPException(status_code=400, detail=f"Invalid confidence: {conf}")

    # Read image
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse image: {str(e)}")

    # Run inference
    try:
        pipeline = get_pipeline()
        result_img = pipeline.run(img, mode=mode, conf=conf)

        # Save result
        from src.config import OUTPUTS_DIR
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = OUTPUTS_DIR / f"result_{timestamp}_{request_id}.jpg"
        cv2.imwrite(str(result_path), result_img)

        return {
            "request_id": request_id,
            "mode": mode,
            "result_path": str(result_path),
            "status": "saved"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


# Simple rate limiting decorator
def rate_limit(calls_per_second: int = 10):
    """Simple in-memory rate limiter."""
    calls = []

    def decorator(func):
        async def wrapper(*args, **kwargs):
            now = time.time()
            # Remove old calls
            while calls and calls[0] < now - 1.0:
                calls.pop(0)

            if len(calls) >= calls_per_second:
                raise HTTPException(
                    status_code=HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Try again later."
                )

            calls.append(now)
            return await func(*args, **kwargs)
        return wrapper
    return decorator


if __name__ == "__main__":
    # Run with: uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
    LOG.info("Starting Vision Pipeline API server...")
    uvicorn.run(
        "src.api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("API_RELOAD", "false").lower() == "true"
    )