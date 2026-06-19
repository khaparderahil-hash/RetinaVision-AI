"""
Image preprocessing pipeline for retinal scan analysis.

Handles decoding, resizing, normalization, and encoding of images
to match the EfficientNet-B0 training pipeline.
"""

import base64
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


# ── ImageNet normalization constants (used during training) ──────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default input size for EfficientNet-B0
INPUT_SIZE = (224, 224)


def decode_image(file_bytes: bytes) -> np.ndarray:
    """
    Decode raw file bytes into a BGR numpy array (OpenCV format).

    Args:
        file_bytes: Raw bytes from an uploaded image file.

    Returns:
        BGR image as a uint8 numpy array, shape (H, W, 3).

    Raises:
        ValueError: If the image cannot be decoded.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image. Ensure the file is a valid image format.")
    return image


def preprocess_for_model(image_bgr: np.ndarray, size: Tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """
    Preprocess a BGR image for EfficientNet-B0 inference.

    Pipeline:
        1. Resize to target size
        2. Convert BGR → RGB
        3. Scale pixel values to [0, 1]
        4. Normalize with ImageNet mean/std
        5. Transpose to CHW format
        6. Add batch dimension → (1, 3, H, W)

    Args:
        image_bgr: Input image in BGR format, shape (H, W, 3).
        size: Target (height, width) tuple.

    Returns:
        Preprocessed float32 array, shape (1, 3, H, W).
    """
    # Resize
    resized = cv2.resize(image_bgr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)

    # BGR → RGB and scale to [0, 1]
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Normalize with ImageNet statistics
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD

    # HWC → CHW and add batch dimension
    chw = np.transpose(normalized, (2, 0, 1))
    batch = np.expand_dims(chw, axis=0)

    return batch


def apply_circular_crop(image_bgr: np.ndarray) -> np.ndarray:
    """
    Apply a circular crop to emphasize the retinal region.

    Retinal images typically have a circular field of view against a
    dark background. This crops to that circular area for cleaner display.

    Args:
        image_bgr: Input BGR image.

    Returns:
        Cropped BGR image with black outside the circular region.
    """
    h, w = image_bgr.shape[:2]
    center = (w // 2, h // 2)
    radius = min(center[0], center[1])

    # Create circular mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)

    # Apply mask
    result = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)
    return result


def create_gradcam_overlay(
    original_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap with the original image.

    Args:
        original_bgr: Original image in BGR, shape (H, W, 3), uint8.
        heatmap: Single-channel heatmap, shape (H', W'), float in [0, 1].
        alpha: Heatmap opacity (0 = fully transparent, 1 = fully opaque).
        colormap: OpenCV colormap to apply to the heatmap.

    Returns:
        Blended BGR image, shape (H, W, 3), uint8.
    """
    h, w = original_bgr.shape[:2]

    # Resize heatmap to match original image
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Normalize to [0, 255] and apply colormap
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)

    # Blend
    overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap_colored, alpha, 0)
    return overlay


def encode_image_base64(image_bgr: np.ndarray, format: str = "png") -> str:
    """
    Encode a BGR numpy image to a base64 string.

    Args:
        image_bgr: Image in BGR format, uint8.
        format: Output format ('png' or 'jpg').

    Returns:
        Base64-encoded string of the image.
    """
    # Convert BGR → RGB for PIL
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    buffer = io.BytesIO()
    pil_image.save(buffer, format=format.upper())
    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode("utf-8")


def get_display_image(image_bgr: np.ndarray, max_size: int = 512) -> np.ndarray:
    """
    Resize an image for display purposes (keeping aspect ratio).

    Args:
        image_bgr: Input BGR image.
        max_size: Maximum dimension (width or height).

    Returns:
        Resized BGR image.
    """
    h, w = image_bgr.shape[:2]
    if max(h, w) <= max_size:
        return image_bgr.copy()

    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
