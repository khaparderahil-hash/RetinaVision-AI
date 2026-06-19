"""
ONNX Model Service for Diabetic Retinopathy inference.

Loads an ONNX model exported from EfficientNet-B0 (with feature map output)
and runs inference using ONNX Runtime on CPU.
"""

import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ModelService:
    """
    Manages ONNX model loading and inference for DR classification.

    The ONNX model is expected to have:
        - Input:  'input' — float32 tensor of shape (1, 3, 224, 224)
        - Output: 'logits' — float32 tensor of shape (1, 5)
        - Output: 'features' — float32 tensor of shape (1, 1280, 7, 7) (optional)

    If 'features' is available, it's used for CAM-based heatmap generation.
    """

    CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    NUM_CLASSES = 5
    INPUT_SIZE = (224, 224)

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.session = None
        self.input_name: Optional[str] = None
        self.output_names: list = []
        self.has_features_output: bool = False
        self.classifier_weights: Optional[np.ndarray] = None
        self.model_path: Optional[str] = None
        self._load_model()

    def _load_model(self):
        """Attempt to load the ONNX model from the model directory."""
        try:
            import onnxruntime as ort

            # Search for .onnx files in the model directory
            onnx_files = list(self.model_dir.glob("*.onnx"))

            if not onnx_files:
                raise FileNotFoundError(
                    f"No .onnx model files found in '{self.model_dir}'. "
                    "Please place the exported ONNX model in this directory."
                )

            # Use the first .onnx file found (or specifically 'dr_model.onnx')
            target = self.model_dir / "dr_model.onnx"
            model_path = target if target.exists() else onnx_files[0]

            logger.info(f"Loading ONNX model from: {model_path}")

            # Configure ONNX Runtime session for CPU
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session_options.intra_op_num_threads = os.cpu_count() or 4
            session_options.inter_op_num_threads = 1

            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

            # Cache input/output metadata
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            self.has_features_output = len(self.output_names) > 1

            self.model_path = str(model_path)

            # Load classifier weights for CAM computation (if exported)
            weights_path = self.model_dir / "classifier_weights.npy"
            if weights_path.exists():
                self.classifier_weights = np.load(str(weights_path))
                logger.info("Loaded classifier weights for CAM heatmap generation.")

            logger.info(
                f"Model loaded successfully. "
                f"Inputs: {self.input_name}, "
                f"Outputs: {self.output_names}, "
                f"Features output: {self.has_features_output}"
            )

        except ImportError:
            logger.error("onnxruntime is not installed.")
            raise
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise

    def predict(self, preprocessed_input: np.ndarray) -> Dict:
        """
        Run inference on a preprocessed image.

        Args:
            preprocessed_input: Float32 array of shape (1, 3, 224, 224),
                                already normalized with ImageNet statistics.

        Returns:
            Dictionary with keys:
                - 'probabilities': np.ndarray of shape (5,)
                - 'predicted_class': int (0-4)
                - 'confidence': float
                - 'features': np.ndarray or None (for CAM, if available)
                - 'processing_time_ms': float
        """
        start_time = time.perf_counter()

        result = self._onnx_predict(preprocessed_input)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        result["processing_time_ms"] = round(elapsed_ms, 2)

        return result

    def _onnx_predict(self, preprocessed_input: np.ndarray) -> Dict:
        """Run real ONNX inference."""
        outputs = self.session.run(self.output_names, {self.input_name: preprocessed_input})

        logits = outputs[0]  # Shape: (1, 5)
        features = outputs[1] if self.has_features_output else None  # Shape: (1, 1280, 7, 7)

        # Softmax to get probabilities
        probabilities = self._softmax(logits[0])
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        return {
            "probabilities": probabilities,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "features": features[0] if features is not None else None,
        }

    def compute_cam(
        self, features: np.ndarray, predicted_class: int
    ) -> Optional[np.ndarray]:
        """
        Compute a Class Activation Map from feature maps + classifier weights.

        This is a PyTorch-free alternative to Grad-CAM that produces
        visually similar heatmaps using the CAM technique.

        Args:
            features: Feature maps of shape (C, H, W) from the last conv layer.
            predicted_class: The predicted class index (0-4).

        Returns:
            Heatmap of shape (H, W) with values in [0, 1], or None if weights
            are unavailable.
        """
        if self.classifier_weights is None:
            # Fallback: use mean activation as a rough saliency map
            heatmap = np.mean(features, axis=0)
            heatmap = np.maximum(heatmap, 0)
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            return heatmap

        # CAM = weighted sum of feature maps using classifier weights for
        # the predicted class
        weights = self.classifier_weights[predicted_class]  # Shape: (C,)

        # Weighted combination of feature maps
        cam = np.zeros(features.shape[1:], dtype=np.float32)  # (H, W)
        for i, w in enumerate(weights):
            cam += w * features[i]

        # ReLU — only keep positive activations
        cam = np.maximum(cam, 0)

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def get_info(self) -> Dict:
        """Return model metadata."""
        return {
            "model_name": "EfficientNet-B0",
            "input_size": [self.INPUT_SIZE[0], self.INPUT_SIZE[1], 3],
            "num_classes": self.NUM_CLASSES,
            "class_names": self.CLASS_NAMES,
            "model_file": self.model_path,
        }
