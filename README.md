<div align="center">

# 🔬 RetinaVision AI

### AI-Powered Diabetic Retinopathy Detection with Explainable AI

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**A clinical-grade telemedicine application that classifies retinal fundus images into 5 severity stages of Diabetic Retinopathy, with Grad-CAM heatmaps showing exactly where the AI detects disease markers.**

[Getting Started](#-quick-start) · [Features](#-key-features) · [API Docs](#-api-reference) · [Training Guide](#-model-training) · [Contributing](CONTRIBUTING.md)

</div>

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| 🧠 **EfficientNet-B0** | State-of-the-art lightweight CNN achieving **83.1% accuracy** and **0.844 Cohen's Kappa** |
| 🔥 **Explainable AI (Grad-CAM)** | Visual heatmaps highlighting disease regions for clinical transparency |
| ⚡ **ONNX Runtime Inference** | Fast CPU-only inference (~150ms per image) — no GPU required |
| 📊 **5-Class Classification** | No DR → Mild → Moderate → Severe → Proliferative |
| 🖨️ **Clinical Reports** | Export professional PDF-ready screening reports |
| 🩺 **Clinical Guidance** | Stage-specific treatment recommendations and urgency levels |
| 📈 **Analytics Dashboard** | Training curves, confusion matrix, and class distribution visualizations |
| 🌙 **Premium Dark UI** | Glassmorphism design with smooth micro-animations |

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  Kaggle / Colab (Training)                   │
│   APTOS 2019 Dataset → EfficientNet-B0 → ONNX Export         │
│   3,662 fundus images   PyTorch + timm    + Grad-CAM weights │
└─────────────────────────────┬────────────────────────────────┘
                              │  Download .onnx + .npy
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                    Local Machine (Inference)                 │
│                                                              │
│  ┌─────────────────────┐         ┌─────────────────────┐     │
│  │  Streamlit Frontend │  HTTP   │  FastAPI Backend    │     │
│  │  (:8501)            │ ◄─────► │  (:8000)            │     │
│  │                     │  JSON   │                     │     │
│  │  • Upload / Gallery │         │  • ONNX Inference   │     │
│  │  • Results Display  │         │  • Grad-CAM Heatmap │     │
│  │  • PDF Report Gen   │         │  • Image Processing │     │
│  │  • Session History  │         │  • RESTful API      │     │
│  └─────────────────────┘         └─────────────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
RetinaVision-AI/
│
├── backend/                        # FastAPI inference server
│   ├── main.py                     # API endpoints & middleware
│   ├── model_service.py            # ONNX model loading & inference
│   ├── gradcam_service.py          # Grad-CAM heatmap generation
│   ├── image_processing.py         # Image preprocessing pipeline
│   └── schemas.py                  # Pydantic request/response models
│
├── frontend/                       # Streamlit clinical dashboard
│   ├── app.py                      # Main dashboard application
│   ├── styles.py                   # Custom CSS (dark medical theme)
│   ├── components.py               # Reusable UI components
│   └── .streamlit/config.toml      # Streamlit theme configuration
│
├── colab/                          # Training infrastructure
│   ├── train_efficientnet.py       # Complete training pipeline
│   └── COLAB_GUIDE.md              # Step-by-step training instructions
│
├── models/                         # Model artifacts (gitignored)
│   ├── dr_model.onnx               # Exported ONNX model
│   └── classifier_weights.npy      # FC layer weights for Grad-CAM
│
├── Data/                           # Dataset & results (gitignored)
│   ├── aptos2019-blindness-detection/
│   └── results/                    # Training plots & metrics
│
├── requirements.txt                # Python dependencies
├── run.bat                         # Windows one-click launcher
├── CONTRIBUTING.md                 # Contribution guidelines
├── LICENSE                         # MIT License
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+** (Anaconda recommended)
- ~500 MB disk space for dependencies
- No GPU required — runs entirely on CPU

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/RetinaVision-AI.git
cd RetinaVision-AI

# Install all dependencies
pip install -r requirements.txt
```

### 2. Train the Model (Kaggle/Colab)

Follow the [Training Guide](colab/COLAB_GUIDE.md) to train on the APTOS 2019 dataset and export the model.

After training, place the exported files in `models/`:

```
models/
├── dr_model.onnx               # ~16 MB
└── classifier_weights.npy      # ~5 KB
```

### 3. Launch

**Option A — One-click (Windows):**
```bash
run.bat
```

**Option B — Manual:**
```bash
# Terminal 1: Start backend
cd backend && python main.py

# Terminal 2: Start frontend
cd frontend && streamlit run app.py --server.port 8501
```

### 4. Open Dashboard

Navigate to **http://localhost:8501** in your browser.

---

## 📡 API Reference

The FastAPI backend exposes a RESTful API with auto-generated Swagger docs at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Server health check & model status |
| `GET`  | `/model-info` | Model architecture metadata |
| `POST` | `/predict` | Upload image → DR prediction + Grad-CAM |

### `POST /predict`

**Request:** `multipart/form-data` with an image file (JPEG, PNG, BMP, TIFF, WebP — max 20MB)

**Response:**
```json
{
  "prediction": "Moderate (Stage 2)",
  "stage": 2,
  "confidence": 0.8723,
  "all_probabilities": {
    "No DR": 0.0312,
    "Mild": 0.0501,
    "Moderate": 0.8723,
    "Severe": 0.0389,
    "Proliferative": 0.0075
  },
  "gradcam_image": "<base64 encoded PNG>",
  "original_image": "<base64 encoded PNG>",
  "processing_time_ms": 142.3
}
```

---

## 🎨 DR Severity Scale

| Stage | Classification | Urgency | Clinical Action |
|:-----:|---------------|---------|-----------------|
| **0** | 🟢 No DR | Low | Annual routine screening |
| **1** | 🟡 Mild NPDR | Moderate | Monitor, rescreen in 6–12 months |
| **2** | 🟠 Moderate NPDR | Moderate-High | Specialist referral in 4–6 months |
| **3** | 🔴 Severe NPDR | High | Urgent referral within 2–4 weeks |
| **4** | 🔴 Proliferative DR | Critical | Immediate intervention (24–48 hrs) |

---

## 🧠 Model Training

| Parameter | Value |
|-----------|-------|
| Architecture | EfficientNet-B0 (`timm`) |
| Framework | PyTorch → ONNX export |
| Dataset | [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) |
| Training Images | 3,662 fundus photographs |
| Best Validation Accuracy | **83.1%** |
| Cohen's Quadratic Kappa | **0.8442** |
| Inference Runtime | ONNX Runtime (CPU) |
| Avg. Inference Time | ~150ms per image |

See the complete [Training Guide](colab/COLAB_GUIDE.md) for reproducing results on Kaggle or Google Colab.

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|------------|
| **Deep Learning** | EfficientNet-B0 via `timm` |
| **Training** | PyTorch + Kaggle T4 GPU |
| **Inference** | ONNX Runtime (CPU-optimized) |
| **Explainability** | Gradient-weighted Class Activation Mapping (Grad-CAM) |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit with custom CSS |
| **Image Processing** | OpenCV + Pillow |
| **Data Validation** | Pydantic v2 |

---

## 🤝 Contributing

Contributions are welcome! Please read the [Contributing Guide](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

---

## ⚠️ Disclaimer

> **This application is for research and educational purposes only.** It is not intended as a substitute for professional medical diagnosis. All results should be verified by a certified ophthalmologist before making any clinical decisions.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for Ophthalmic AI Research**

</div>
