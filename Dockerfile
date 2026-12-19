# Multi-Task Vision Pipeline - Docker Container
# Week 2: Containerization

FROM python:3.11-slim

LABEL maintainer="Claude Code"
LABEL description="Multi-Task Vision Pipeline: Detection + Segmentation"
LABEL version="1.0.0"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_PRELOAD_MODELS=true \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY app.py .
COPY configs/ ./configs/

# Create necessary directories
RUN mkdir -p /app/data /app/outputs /app/runs

# Download default models at build time (optional - speeds up first run)
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n-seg.pt')" 2>/dev/null || echo "Models will be downloaded on first run"

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

# Run the app
CMD ["python", "app.py"]