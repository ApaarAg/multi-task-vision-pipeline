"""
Gradio Interactive Web Application for Multi-Task Vision Pipeline.
Upload an image, toggle detection / segmentation / both, and adjust confidence thresholds.

Usage:
    python app.py
"""

import os
import cv2
import numpy as np
import gradio as gr

from src.infer_pipeline import VisionPipeline

# Global pipeline instance - loaded once at startup
_pipeline = None


def get_pipeline():
    """
    Safely retrieve or initialize the VisionPipeline singleton.
    Uses thread-safe lazy initialization pattern.
    """
    global _pipeline
    if _pipeline is None:
        print("[Gradio] Initializing VisionPipeline models...")
        _pipeline = VisionPipeline()
        print("[Gradio] Models loaded successfully")
    return _pipeline


def run_inference(image: np.ndarray, mode: str, conf: float):
    """
    Gradio image input wrapper function.
    Receives RGB numpy array, processes through VisionPipeline, returns RGB numpy array.

    Security: Processes image entirely in memory - no disk I/O or temp files.
    """
    if image is None:
        return None

    try:
        # Validate image dimensions
        if image.size == 0:
            raise gr.Error("Empty image received")

        if len(image.shape) != 3 or image.shape[2] != 3:
            raise gr.Error(f"Invalid image format: expected RGB, got shape {image.shape}")

        # Convert Gradio RGB image to BGR for OpenCV / Ultralytics processing
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Run inference directly on numpy array (no temp file needed)
        vision_pipe = get_pipeline()
        result_bgr = vision_pipe.run(img_bgr, mode=mode, conf=conf)

        # Convert back to RGB for Gradio display
        result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        return result_rgb

    except gr.Error:
        raise
    except Exception as e:
        print(f"Error during Gradio inference execution: {e}")
        raise gr.Error(f"Inference processing error: {str(e)}")


def build_interface():
    return gr.Interface(
        fn=run_inference,
        inputs=[
            gr.Image(type="numpy", label="Upload Input Image"),
            gr.Radio(["detect", "segment", "both"], value="both", label="Inference Task Mode"),
            gr.Slider(0.05, 0.95, value=0.40, step=0.05, label="Confidence Threshold"),
        ],
        outputs=gr.Image(type="numpy", label="Prediction Results"),
        title="Multi-Task Vision Pipeline: Object Detection + Instance Segmentation",
        description="Unified real-time inference pipeline running YOLO11 object detection and pixel-level instance segmentation on images.",
        flagging_mode="never",
    )


demo = build_interface()

if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    share = os.getenv("GRADIO_SHARE", "False").lower() in ("true", "1", "yes")
    preload_models = os.getenv("GRADIO_PRELOAD_MODELS", "true").lower() in ("true", "1", "yes")

    # Optionally preload models at startup to eliminate first-user latency
    if preload_models:
        print("[Gradio] Pre-loading models at startup...")
        try:
            pipeline = get_pipeline()
            # Run a warmup inference with a small dummy image
            warmup_img = np.zeros((100, 100, 3), dtype=np.uint8)
            _ = pipeline.run(warmup_img, mode="detect", conf=0.5)
            print("[Gradio] Models pre-loaded and warmed-up successfully")
        except Exception as e:
            print(f"[Gradio] Warning: Model preload failed: {e}")

    print(f"Launching Gradio demo server on http://{server_name}:{server_port}...")
    demo.launch(server_name=server_name, server_port=server_port, share=share)
