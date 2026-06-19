"""
FastAPI Backend for Telemedicine AI — Diabetic Retinopathy Detection.

Endpoints:
    POST /predict       — Upload a retinal image and get DR severity + Grad-CAM heatmap
    GET  /health        — Health check (model loaded, uptime, version)
    GET  /model-info    — Model metadata (architecture, classes, input size)

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from gradcam_service import GradCAMService
from image_processing import (
    decode_image,
    encode_image_base64,
    get_display_image,
    preprocess_for_model,
)
from model_service import ModelService
from schemas import (
    SEVERITY_DISPLAY,
    SEVERITY_LABELS,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

# ── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("telemedicine-api")

# ── Global Services ──────────────────────────────────────────────────────────
model_service: ModelService = None
gradcam_service: GradCAMService = None

# ── Constants ────────────────────────────────────────────────────────────────
APP_VERSION = "1.0.0"
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# Resolve the model directory relative to this file
BACKEND_DIR = Path(__file__).parent.resolve()
MODEL_DIR = BACKEND_DIR.parent / "models"


# ── Lifespan (startup / shutdown) ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup, clean up on shutdown."""
    global model_service, gradcam_service

    logger.info("=" * 60)
    logger.info("  Telemedicine AI — Starting Up")
    logger.info("=" * 60)

    # Initialize model service
    model_service = ModelService(model_dir=str(MODEL_DIR))
    gradcam_service = GradCAMService()

    logger.info(f"✅ Model loaded from: {model_service.model_path}")

    logger.info(f"📡 API ready at http://localhost:8000")
    logger.info(f"📖 Docs at http://localhost:8000/docs")

    yield  # ← Application runs here

    logger.info("Shutting down Telemedicine AI backend.")


# ── FastAPI Application ──────────────────────────────────────────────────────
app = FastAPI(
    title="Telemedicine AI — Diabetic Retinopathy Detection",
    description=(
        "Upload retinal fundus images to detect Diabetic Retinopathy severity "
        "(Stages 0-4) with Explainable AI (Grad-CAM) heatmaps."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

# CORS — allow Streamlit frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — redirect to docs."""
    return {
        "message": "Telemedicine AI Backend",
        "docs": "/docs",
        "version": APP_VERSION,
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check if the server and model are operational."""
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        device="CPU",
        version=APP_VERSION,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get metadata about the loaded model."""
    info = model_service.get_info()
    return ModelInfoResponse(**info)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    """
    Predict Diabetic Retinopathy severity from a retinal fundus image.

    Upload a retinal image (JPEG, PNG, BMP, TIFF, or WebP) and receive:
    - Predicted severity stage (0-4)
    - Confidence score
    - Probability distribution across all classes
    - Grad-CAM heatmap overlay (base64-encoded PNG)
    - Processing time

    **File size limit:** 20 MB
    """
    # ── Validate file ────────────────────────────────────────────────────
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file.",
        )

    # Check extension
    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {ext}. Supported: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Read file bytes
    file_bytes = await file.read()

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(file_bytes) / 1024 / 1024:.1f} MB). Maximum: 20 MB.",
        )

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    # ── Process image ────────────────────────────────────────────────────
    try:
        # Decode
        image_bgr = decode_image(file_bytes)
        logger.info(
            f"Image decoded: {file.filename} — shape {image_bgr.shape}"
        )

        # Preprocess for model
        preprocessed = preprocess_for_model(image_bgr)

        # Run inference
        result = model_service.predict(preprocessed)

        # ── Generate Grad-CAM heatmap ────────────────────────────────────
        features = result.get("features")
        predicted_class = result["predicted_class"]

        heatmap = gradcam_service.generate_heatmap(
            features=features,
            predicted_class=predicted_class,
            classifier_weights=model_service.classifier_weights,
        )

        # Create display-sized images
        display_image = get_display_image(image_bgr, max_size=512)

        # Overlay heatmap on original
        overlay = gradcam_service.create_overlay(display_image, heatmap, alpha=0.45)

        # Encode images as base64
        gradcam_b64 = encode_image_base64(overlay)
        original_b64 = encode_image_base64(display_image)

        # ── Build response ───────────────────────────────────────────────
        probabilities = result["probabilities"]
        all_probs = {
            SEVERITY_LABELS[i]: round(float(probabilities[i]), 4)
            for i in range(model_service.NUM_CLASSES)
        }

        response = PredictionResponse(
            prediction=SEVERITY_DISPLAY[predicted_class],
            stage=predicted_class,
            confidence=round(result["confidence"], 4),
            all_probabilities=all_probs,
            gradcam_image=gradcam_b64,
            original_image=original_b64,
            processing_time_ms=result["processing_time_ms"],
        )

        logger.info(
            f"Prediction: {response.prediction} "
            f"(confidence: {response.confidence:.2%}, "
            f"time: {response.processing_time_ms:.1f}ms)"
        )

        return response

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during prediction. Please try again.",
        )


# ── Error Handlers ───────────────────────────────────────────────────────────


@app.exception_handler(413)
async def file_too_large_handler(request, exc):
    return JSONResponse(
        status_code=413,
        content={"detail": "File too large. Maximum size is 20 MB."},
    )


# ── Run directly ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
