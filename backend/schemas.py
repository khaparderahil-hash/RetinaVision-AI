"""
Pydantic schemas for API request and response models.

Defines the data contracts between the FastAPI backend and the Streamlit frontend.
"""

from pydantic import BaseModel, Field
from typing import Dict, Optional


class PredictionResponse(BaseModel):
    """Response returned by the /predict endpoint."""

    prediction: str = Field(
        ...,
        description="Human-readable prediction label, e.g. 'Moderate (Stage 2)'",
        examples=["Moderate (Stage 2)"],
    )
    stage: int = Field(
        ...,
        ge=0,
        le=4,
        description="Numeric severity stage (0-4)",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for the predicted class",
    )
    all_probabilities: Dict[str, float] = Field(
        ...,
        description="Probability distribution across all 5 severity classes",
    )
    gradcam_image: Optional[str] = Field(
        None,
        description="Base64-encoded PNG of the Grad-CAM heatmap overlay",
    )
    original_image: Optional[str] = Field(
        None,
        description="Base64-encoded PNG of the preprocessed original image",
    )
    processing_time_ms: float = Field(
        ...,
        description="Total inference time in milliseconds",
    )



class HealthResponse(BaseModel):
    """Response returned by the /health endpoint."""

    status: str = Field(..., examples=["healthy"])
    model_loaded: bool
    device: str = Field(..., examples=["CPU"])
    version: str = Field(..., examples=["1.0.0"])


class ModelInfoResponse(BaseModel):
    """Response returned by the /model-info endpoint."""

    model_name: str = Field(..., examples=["EfficientNet-B0"])
    input_size: list = Field(..., examples=[[224, 224, 3]])
    num_classes: int = Field(..., examples=[5])
    class_names: list = Field(
        ...,
        examples=[["No DR", "Mild", "Moderate", "Severe", "Proliferative"]],
    )
    model_file: Optional[str] = Field(None, description="Path to the loaded model file")



# ── Constants shared across the application ─────────────────────────────────

SEVERITY_LABELS = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative",
}

SEVERITY_DISPLAY = {
    0: "No DR (Stage 0)",
    1: "Mild (Stage 1)",
    2: "Moderate (Stage 2)",
    3: "Severe (Stage 3)",
    4: "Proliferative (Stage 4)",
}

SEVERITY_COLORS = {
    0: "#22C55E",   # Green
    1: "#EAB308",   # Yellow
    2: "#F97316",   # Orange
    3: "#EF4444",   # Red
    4: "#991B1B",   # Dark Red
}
