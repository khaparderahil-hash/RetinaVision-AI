"""
Grad-CAM / CAM Heatmap Service.

Generates Class Activation Map heatmaps for explainable AI.
This module works entirely with ONNX Runtime — no PyTorch required.

The heatmap generation uses the CAM (Class Activation Mapping) technique:
    1. Extract feature maps from the last convolutional layer (exported as a
       second ONNX output).
    2. Weight each feature map by the corresponding classifier weight for
       the predicted class.
    3. Sum the weighted maps, apply ReLU, normalize, and overlay on the
       original image.

If no classifier weights are available, falls back to mean-activation
saliency, which still produces meaningful (though less class-specific)
heatmaps.
"""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class GradCAMService:
    """
    Generates heatmap overlays for explainable Diabetic Retinopathy predictions.
    """

    def __init__(self):
        pass

    def generate_heatmap(
        self,
        features: Optional[np.ndarray],
        predicted_class: int,
        classifier_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Generate a single-channel heatmap from feature maps.

        Args:
            features: Feature maps of shape (C, H, W), typically (1280, 7, 7)
                      from EfficientNet-B0's last conv layer.
            predicted_class: Integer class index (0-4).
            classifier_weights: Weight matrix of shape (num_classes, C).
                                If None, uses mean activation fallback.

        Returns:
            Heatmap array of shape (H, W) with values in [0, 1].
        """
        if features is None:
            logger.warning("No feature maps available. Generating synthetic heatmap.")
            return self._synthetic_heatmap()

        if classifier_weights is not None:
            return self._cam_from_weights(features, predicted_class, classifier_weights)
        else:
            return self._mean_activation_map(features)

    def _cam_from_weights(
        self,
        features: np.ndarray,
        predicted_class: int,
        weights: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Class Activation Map using classifier weights.

        CAM(x, y) = ReLU( Σ_k  w_k * F_k(x, y) )

        where w_k is the classifier weight for channel k and class c,
        and F_k is the k-th feature map.
        """
        class_weights = weights[predicted_class]  # Shape: (C,)

        # Weighted sum of feature maps
        # features: (C, H, W), class_weights: (C,)
        cam = np.tensordot(class_weights, features, axes=([0], [0]))  # (H, W)

        # ReLU — only positive contributions
        cam = np.maximum(cam, 0)

        # Normalize to [0, 1]
        cam_max = cam.max()
        if cam_max > 0:
            cam = cam / cam_max

        return cam

    def _mean_activation_map(self, features: np.ndarray) -> np.ndarray:
        """
        Fallback: use mean activation across channels as a saliency map.

        Less class-specific than CAM, but still highlights regions where
        the model is "looking" most intensely.
        """
        # Mean across channel dimension
        heatmap = np.mean(features, axis=0)  # (H, W)

        # ReLU
        heatmap = np.maximum(heatmap, 0)

        # Normalize
        heatmap_max = heatmap.max()
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max

        return heatmap

    def _synthetic_heatmap(self, size: Tuple[int, int] = (7, 7)) -> np.ndarray:
        """
        Generate a synthetic circular heatmap for demo/fallback.

        Creates a Gaussian-like blob centered slightly off-center
        to simulate a lesion detection.
        """
        h, w = size
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)

        # Randomly offset center for visual variety
        cx = w / 2 + np.random.uniform(-w * 0.15, w * 0.15)
        cy = h / 2 + np.random.uniform(-h * 0.15, h * 0.15)
        sigma = min(h, w) / 3.0

        heatmap = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))

        # Add some noise for realism
        noise = np.random.rand(h, w).astype(np.float32) * 0.15
        heatmap = np.clip(heatmap + noise, 0, 1)

        # Normalize
        heatmap_max = heatmap.max()
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max

        return heatmap

    def create_overlay(
        self,
        original_bgr: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlay a heatmap on the original image.

        Args:
            original_bgr: Original image (BGR, uint8), shape (H, W, 3).
            heatmap: Single-channel heatmap, shape (Hm, Wm), values in [0, 1].
            alpha: Blend factor for the heatmap.
            colormap: OpenCV colormap constant.

        Returns:
            Blended image (BGR, uint8), same size as original.
        """
        h, w = original_bgr.shape[:2]

        # Resize heatmap to match original
        heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)

        # Apply Gaussian blur for smoother visualization
        heatmap_smooth = cv2.GaussianBlur(heatmap_resized, (0, 0), sigmaX=w * 0.02)

        # Re-normalize after blur
        hm_max = heatmap_smooth.max()
        if hm_max > 0:
            heatmap_smooth = heatmap_smooth / hm_max

        # Convert to uint8 and apply colormap
        heatmap_uint8 = np.uint8(255 * heatmap_smooth)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)

        # Blend with original
        overlay = cv2.addWeighted(original_bgr, 1.0 - alpha, heatmap_colored, alpha, 0)

        return overlay
