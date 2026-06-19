"""
Streamlit Frontend — RetinaVision AI

A premium, portfolio-ready clinical dashboard for Diabetic Retinopathy detection.
Communicates with the FastAPI backend at http://localhost:8000.

Features:
    1. Patient Diagnosis Portal: Upload or select clinical sample retinal scans
       with instant deep learning diagnosis & explainability (Grad-CAM).
    2. Click-to-analyze Interactive Sample Gallery.
    3. Live Clinician Report generation printable directly to PDF.
    4. Model Performance and Analytics Tab: Visualizing training curves,
       confusion matrix, class distribution, and accuracy.
    5. Clinical Reference and Education Tab on DR pathology.
"""

import base64
import io
import os
import time
from datetime import datetime

import numpy as np
import requests
import streamlit as st
from PIL import Image
from streamlit.components.v1 import html

from components import (
    SEVERITY_CONFIG,
    render_confidence_bar,
    render_header,
    render_history_item,
    render_image_with_label,
    render_metric_card,
    render_probability_chart,
    render_severity_badge,
    render_sidebar_about,
    render_upload_placeholder,
)
from styles import get_main_css

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetinaVision AI — DR Diagnostics Portal",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject Custom CSS ────────────────────────────────────────────────────────
st.markdown(get_main_css(), unsafe_allow_html=True)

# ── Constants & Configuration ────────────────────────────────────────────────
BACKEND_URL = os.environ.get("RETINA_BACKEND_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{BACKEND_URL}/predict"
HEALTH_ENDPOINT = f"{BACKEND_URL}/health"
MODEL_INFO_ENDPOINT = f"{BACKEND_URL}/model-info"

# Resolve project root relative to this file (frontend/ -> project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "Data", "results")
APTOS_TRAIN_IMAGES = os.path.join(PROJECT_ROOT, "Data", "aptos2019-blindness-detection", "train_images")

# Pre-selected clinical samples matching each stage of severity
SAMPLE_IMAGES = {
    "Sample 1: No DR": {
        "path": os.path.join(APTOS_TRAIN_IMAGES, "002c21358ce6.png"),
        "stage": 0,
        "filename": "sample_normal_stage0.png",
    },
    "Sample 2: Mild DR": {
        "path": os.path.join(APTOS_TRAIN_IMAGES, "0024cdab0c1e.png"),
        "stage": 1,
        "filename": "sample_mild_stage1.png",
    },
    "Sample 3: Moderate DR": {
        "path": os.path.join(APTOS_TRAIN_IMAGES, "000c1434d8d7.png"),
        "stage": 2,
        "filename": "sample_moderate_stage2.png",
    },
    "Sample 4: Severe DR": {
        "path": os.path.join(APTOS_TRAIN_IMAGES, "0104b032c141.png"),
        "stage": 3,
        "filename": "sample_severe_stage3.png",
    },
    "Sample 5: Proliferative DR": {
        "path": os.path.join(APTOS_TRAIN_IMAGES, "001639a390f0.png"),
        "stage": 4,
        "filename": "sample_proliferative_stage4.png",
    },
}


# ── Session State Initialization ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_original" not in st.session_state:
    st.session_state.last_original = None
if "selected_sample_bytes" not in st.session_state:
    st.session_state.selected_sample_bytes = None
if "selected_sample_name" not in st.session_state:
    st.session_state.selected_sample_name = None

# Patient Metadata state
if "p_name" not in st.session_state:
    st.session_state.p_name = "John Doe"
if "p_id" not in st.session_state:
    st.session_state.p_id = "PT-88392"
if "p_age" not in st.session_state:
    st.session_state.p_age = 56
if "p_gender" not in st.session_state:
    st.session_state.p_gender = "Male"


# ── Helper Functions ─────────────────────────────────────────────────────────

def check_backend_health() -> dict:
    """Check if the FastAPI backend is running and get its status."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=3)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def get_model_info() -> dict:
    """Fetch model metadata from the backend."""
    try:
        response = requests.get(MODEL_INFO_ENDPOINT, timeout=3)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def send_prediction_request(file_bytes: bytes, filename: str) -> dict:
    """Send an image to the /predict endpoint and return the result."""
    try:
        files = {"file": (filename, file_bytes, "image/png")}
        response = requests.post(PREDICT_ENDPOINT, files=files, timeout=30)

        if response.status_code == 200:
            return response.json()
        else:
            error_detail = response.json().get("detail", "Unknown error")
            st.error(f"❌ Prediction failed: {error_detail}")
            return None
    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to the backend server. "
            "Please ensure it's running at `http://localhost:8000`."
        )
        return None
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out. The server may be overloaded.")
        return None
    except Exception as e:
        st.error(f"❌ An unexpected error occurred: {str(e)}")
        return None


def decode_base64_image(b64_string: str) -> Image.Image:
    """Decode a base64 string to a PIL Image."""
    image_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(image_bytes))


def pil_to_base64(img: Image.Image) -> str:
    """Convert a PIL Image to a base64 string for report printing."""
    buffered = io.BytesIO()
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode()


def render_printable_report(patient_info: dict, result: dict, original_b64: str, gradcam_b64: str):
    """Render a beautiful clinician report visible in print mode and styled for PDF saving."""
    config = SEVERITY_CONFIG.get(result["stage"], SEVERITY_CONFIG[0])
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = f"RV-{patient_info['id']}-{int(time.time()) % 100000}"
    
    html_template = """
        <div class="print-report-container glass-card animate-in" style="margin-top: 2rem;">
            <!-- Report Header -->
            <div style="display: flex; justify-content: space-between; border-bottom: 2px solid var(--accent-blue); padding-bottom: 15px; margin-bottom: 20px;">
                <div>
                    <h2 style="margin: 0; color: var(--text-primary); font-family: 'Outfit', sans-serif;">RetinaVision AI Screening Report</h2>
                    <p style="margin: 4px 0 0 0; font-size: 0.85rem; color: var(--text-secondary);">Ophthalmic Diagnostics & Deep Learning Analysis</p>
                </div>
                <div style="text-align: right;">
                    <p style="margin: 0; font-weight: 700; color: var(--text-primary);">Report ID: __REPORT_ID__</p>
                    <p style="margin: 4px 0 0 0; font-size: 0.85rem; color: var(--text-secondary);">Date: __CURRENT_TIME__</p>
                </div>
            </div>
            
            <!-- Patient & Clinical Metadata -->
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; background: rgba(255,255,255,0.02); padding: 12px 18px; border-radius: var(--radius-md); margin-bottom: 20px; border: 1px solid var(--border-subtle);">
                <div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Patient Name</span><br>
                    <strong style="color: var(--text-primary); font-size: 0.95rem;">__PATIENT_NAME__</strong>
                </div>
                <div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Patient ID</span><br>
                    <strong style="color: var(--text-primary); font-size: 0.95rem;">__PATIENT_ID__</strong>
                </div>
                <div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Age / Gender</span><br>
                    <strong style="color: var(--text-primary); font-size: 0.95rem;">__PATIENT_AGE__ yrs / __PATIENT_GENDER__</strong>
                </div>
                <div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Screening Mode</span><br>
                    <strong style="color: var(--text-primary); font-size: 0.95rem;">ONNX-CPU Live</strong>
                </div>
            </div>
            
            <!-- AI Diagnosis Summary -->
            <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 20px; margin-bottom: 20px;">
                <div style="border: 1px solid rgba(255,255,255,0.06); padding: 16px; border-radius: var(--radius-md); background: rgba(255,255,255,0.01);">
                    <h3 style="margin-top: 0; margin-bottom: 10px; font-size: 1.1rem; font-family: 'Outfit';">AI Diagnostic Impression</h3>
                    <div style="font-size: 1.3rem; font-weight: 800; color: __COLOR__; display: flex; align-items: center; gap: 8px;">
                        __ICON__ __LABEL__ (Stage __STAGE__)
                    </div>
                    <p style="margin: 8px 0 0 0; font-size: 0.9rem; line-height: 1.5; color: var(--text-secondary);">__DESCRIPTION__</p>
                </div>
                <div style="border: 1px solid rgba(255,255,255,0.06); padding: 16px; border-radius: var(--radius-md); background: rgba(255,255,255,0.01); text-align: center; display: flex; flex-direction: column; justify-content: center; align-items: center;">
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Diagnosis Confidence</span>
                    <div style="font-size: 2.2rem; font-weight: 800; color: var(--text-primary); font-family: 'Outfit'; margin: 4px 0;">
                        __CONFIDENCE__%
                    </div>
                    <span style="font-size: 0.75rem; color: __COLOR__; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">__URGENCY__</span>
                </div>
            </div>
            
            <!-- Clinical Images Section -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px;">
                <div style="text-align: center;">
                    <div style="border: 1px solid var(--border-subtle); border-radius: var(--radius-md); overflow: hidden; background: #000; padding: 4px;">
                        <img src="data:image/jpeg;base64,__ORIG_B64__" style="width: 100%; height: auto; display: block; border-radius: var(--radius-sm);" />
                    </div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: 0.08em; display: block; margin-top: 8px;">Original Retinal Fundus Scan</span>
                </div>
                <div style="text-align: center;">
                    <div style="border: 1px solid var(--border-subtle); border-radius: var(--radius-md); overflow: hidden; background: #000; padding: 4px;">
                        <img src="data:image/png;base64,__CAM_B64__" style="width: 100%; height: auto; display: block; border-radius: var(--radius-sm);" />
                    </div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 700; letter-spacing: 0.08em; display: block; margin-top: 8px;">AI Attention Heatmap (Grad-CAM)</span>
                </div>
            </div>
            
            <!-- Recommendations & Signoff -->
            <div style="border-top: 1px solid var(--border-subtle); padding-top: 15px; display: grid; grid-template-columns: 2fr 1fr; gap: 30px;">
                <div>
                    <h4 style="margin: 0 0 6px 0; color: var(--text-primary); font-size: 0.95rem; font-weight: 700;">Recommended Clinical Protocol</h4>
                    <p style="margin: 0; font-size: 0.85rem; line-height: 1.5; color: var(--text-secondary);">__CLINICIAN_NOTE__</p>
                </div>
                <div style="text-align: right; display: flex; flex-direction: column; justify-content: flex-end; align-items: flex-end; padding-top: 10px;">
                    <div style="border-bottom: 1px dashed var(--text-muted); width: 150px; margin-bottom: 6px; height: 30px;"></div>
                    <span style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Authorized Sign-off</span>
                    <span style="font-size: 0.75rem; color: var(--text-secondary); margin-top: 2px;">RetinaVision AI Screening Portal</span>
                </div>
            </div>
        </div>
    """
    
    html_output = html_template \
        .replace("__REPORT_ID__", report_id) \
        .replace("__CURRENT_TIME__", current_time) \
        .replace("__PATIENT_NAME__", patient_info["name"]) \
        .replace("__PATIENT_ID__", patient_info["id"]) \
        .replace("__PATIENT_AGE__", str(patient_info["age"])) \
        .replace("__PATIENT_GENDER__", patient_info["gender"]) \
        .replace("__COLOR__", config["color"]) \
        .replace("__ICON__", config["icon"]) \
        .replace("__LABEL__", config["label"]) \
        .replace("__STAGE__", str(result["stage"])) \
        .replace("__DESCRIPTION__", config["description"]) \
        .replace("__CONFIDENCE__", f"{result['confidence'] * 100:.1f}") \
        .replace("__URGENCY__", config["urgency"]) \
        .replace("__ORIG_B64__", original_b64) \
        .replace("__CAM_B64__", gradcam_b64) \
        .replace("__CLINICIAN_NOTE__", config["clinician_note"])

    st.markdown(html_output, unsafe_allow_html=True)



# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<h2 style="margin-bottom: 0.2rem; font-family: \'Outfit\'; font-weight: 800;">🔬 RetinaVision</h2>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="color: #6B7280; font-size: 0.85rem; margin-top: 0; font-weight: 500;">Clinical AI Assistant</p>',
        unsafe_allow_html=True,
    )

    # ── Backend Status ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🖥️ Diagnostic Engine")

    health = check_backend_health()
    is_connected = health is not None

    if is_connected:
        st.markdown(f"**Status:** 🟢 Backend Online")
        st.markdown(f"**Device:** {health.get('device', 'N/A')}")
        st.markdown(f"**Version:** {health.get('version', 'N/A')}")

        model_info = get_model_info()
        if model_info:
            st.markdown(f"**Architecture:** {model_info.get('model_name', 'N/A')}")
            input_size = model_info.get("input_size", [])
            if input_size:
                st.markdown(f"**Resolution:** {input_size[0]}×{input_size[1]} RGB")
    else:
        st.markdown("**Status:** 🔴 Backend Offline")
        st.markdown(
            '<p style="color: #EF4444; font-size: 0.8rem; line-height: 1.4;">'
            "Start backend engine with:<br>"
            "<code>cd backend && python main.py</code></p>",
            unsafe_allow_html=True,
        )

    # ── Prediction History ───────────────────────────────────────────────
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Session History")

        for entry in reversed(st.session_state.history[-8:]):
            render_history_item(
                filename=entry["filename"],
                stage=entry["stage"],
                confidence=entry["confidence"],
                timestamp=entry["timestamp"],
            )

        if st.button("🗑️ Clear Logs", key="clear_history_btn", use_container_width=True):
            st.session_state.history = []
            st.session_state.last_result = None
            st.session_state.last_original = None
            st.session_state.selected_sample_bytes = None
            st.session_state.selected_sample_name = None
            st.rerun()

    # About Section
    render_sidebar_about()


# ── Main Content Area ────────────────────────────────────────────────────────

render_header(is_connected=is_connected)

# Main Navigation Tabs using custom Capsule style class
tab_diag, tab_performance, tab_guide = st.tabs(
    ["🔍 Patient Diagnosis", "📈 Model Performance & Analytics", "📖 Clinical Reference Guide"]
)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: Patient Diagnosis
# ─────────────────────────────────────────────────────────────────────────────
with tab_diag:
    result = st.session_state.last_result
    original = st.session_state.last_original

    # ── CASE A: Active Diagnosis Display ──────────────────────────────────────
    if result is not None and original is not None:
        col_rip1, col_rip2 = st.columns([3, 1])
        with col_rip1:
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.015); border: 1px solid var(--glass-border); padding: 12px 20px; border-radius: var(--radius-md); font-size: 0.95rem; color: var(--text-secondary); display: flex; align-items: center; gap: 15px;">
                    <span>👤 Patient: <strong>{st.session_state.p_name}</strong></span> |
                    <span>ID: <strong>{st.session_state.p_id}</strong></span> |
                    <span>Age: <strong>{st.session_state.p_age} yrs</strong></span> |
                    <span>Gender: <strong>{st.session_state.p_gender}</strong></span>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col_rip2:
            if st.button("🔄 Analyze New Scan", key="new_diagnosis_btn", use_container_width=True):
                st.session_state.selected_sample_bytes = None
                st.session_state.selected_sample_name = None
                st.session_state.last_result = None
                st.session_state.last_original = None
                st.rerun()
    # ── CASE B: Upload/Input state (no active prediction) ─────────────────────
    else:
        # 1. Patient Metadata Form
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="sample-gallery-title">👤 Patient & Consultation Metadata</div>', unsafe_allow_html=True)
        
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        with col_p1:
            st.session_state.p_name = st.text_input("Patient Name", value=st.session_state.p_name)
        with col_p2:
            st.session_state.p_id = st.text_input("Patient ID", value=st.session_state.p_id)
        with col_p3:
            st.session_state.p_age = st.number_input("Age (Years)", min_value=1, max_value=120, value=st.session_state.p_age)
        with col_p4:
            st.session_state.p_gender = st.selectbox("Gender", ["Male", "Female", "Other"], index=["Male", "Female", "Other"].index(st.session_state.p_gender))
        st.markdown('</div>', unsafe_allow_html=True)

        # 2. Interactive Sample Gallery
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="sample-gallery-title">🧪 Quick Test: Select Clinical Sample Scan</div>', unsafe_allow_html=True)
        
        col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
        cols_s = [col_s1, col_s2, col_s3, col_s4, col_s5]
        
        for idx, (name, info) in enumerate(SAMPLE_IMAGES.items()):
            with cols_s[idx]:
                # Load and display thumbnail
                if os.path.exists(info["path"]):
                    try:
                        thumb_img = Image.open(info["path"])
                        # Create small thumbnail to load fast
                        thumb_img.thumbnail((120, 120))
                        st.image(thumb_img, use_container_width=True)
                        st.markdown(
                            f'<div style="text-align: center; font-size: 0.8rem; font-weight: 600; margin-bottom: 6px; color: var(--text-secondary);">'
                            f'Stage {info["stage"]}: {["No DR", "Mild", "Moderate", "Severe", "Prolif."][info["stage"]]}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        
                        if st.button("Select & Analyze", key=f"select_sample_{idx}", use_container_width=True):
                            with open(info["path"], "rb") as f:
                                bytes_content = f.read()
                            st.session_state.selected_sample_bytes = bytes_content
                            st.session_state.selected_sample_name = info["filename"]
                            
                            # Clear existing results
                            st.session_state.last_result = None
                            st.session_state.last_original = None
                            
                            # Trigger analysis instantly
                            if not is_connected:
                                st.error("❌ Backend is offline. Cannot perform analysis.")
                            else:
                                with st.spinner(f"🔬 Instantly analyzing Stage {info['stage']} sample..."):
                                    result = send_prediction_request(bytes_content, info["filename"])
                                    if result:
                                        st.session_state.last_result = result
                                        st.session_state.last_original = Image.open(io.BytesIO(bytes_content))
                                        # Record history
                                        st.session_state.history.append({
                                            "filename": info["filename"],
                                            "stage": result["stage"],
                                            "confidence": result["confidence"],
                                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                                        })
                                st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.info(f"Sample {info['stage']} not found in path.")
        st.markdown('</div>', unsafe_allow_html=True)

        # 3. File Upload Zone
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload Retinal Fundus Image",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "webp"],
            label_visibility="collapsed",
        )

        file_bytes = None
        file_name = ""

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_name = uploaded_file.name
            # Clear selected sample to avoid mismatch
            st.session_state.selected_sample_bytes = None
            st.session_state.selected_sample_name = None
        elif st.session_state.selected_sample_bytes is not None:
            file_bytes = st.session_state.selected_sample_bytes
            file_name = st.session_state.selected_sample_name

        if file_bytes is None:
            render_upload_placeholder()
        else:
            # We have an image loaded, either sample or uploaded
            preview_img = Image.open(io.BytesIO(file_bytes))
            st.markdown(
                f'<div style="text-align: center; margin-top: 10px; font-weight: 500; color: var(--text-secondary);">'
                f'Loaded file: <code>{file_name}</code>'
                f'</div>',
                unsafe_allow_html=True
            )

            col_act1, col_act2, col_act3 = st.columns([1, 2, 1])
            with col_act2:
                st.markdown('<div style="display: flex; gap: 10px; margin-top: 15px;">', unsafe_allow_html=True)
                analyze_clicked = st.button("🔍 Run Full AI Diagnosis", use_container_width=True, type="primary")
                
                # Reset button
                if st.button("❌ Clear Scan", use_container_width=True):
                    st.session_state.selected_sample_bytes = None
                    st.session_state.selected_sample_name = None
                    st.session_state.last_result = None
                    st.session_state.last_original = None
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            if analyze_clicked:
                if not is_connected:
                    st.error("❌ Backend server offline. Please start it to execute predictions.")
                else:
                    with st.spinner("🔬 Running pre-processing and model inference..."):
                        result = send_prediction_request(file_bytes, file_name)
                    
                    if result:
                        st.session_state.last_result = result
                        st.session_state.last_original = preview_img
                        
                        st.session_state.history.append({
                            "filename": file_name,
                            "stage": result["stage"],
                            "confidence": result["confidence"],
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                        })
                        st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # 4. Results Panel
    result = st.session_state.last_result
    original = st.session_state.last_original

    if result is not None and original is not None:
        st.markdown("---")
        
        # Heading & Options
        col_hdr1, col_hdr2 = st.columns([2, 1])
        with col_hdr1:
            st.markdown('<h2 style="margin-bottom: 0.2rem; font-family: \'Outfit\';">📋 Diagnosis Findings</h2>', unsafe_allow_html=True)
        with col_hdr2:
            view_mode = st.radio(
                "Visualization Layout",
                ["Side-by-Side", "Attention Heatmap Only", "Original Only"],
                horizontal=True,
                label_visibility="collapsed"
            )

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        col_diag_card, col_metrics_card = st.columns([3, 2])

        with col_diag_card:
            render_severity_badge(result["stage"], result["confidence"])
            render_confidence_bar(result["confidence"], result["stage"])

        with col_metrics_card:
            st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
            
            # Severity color matching
            sev_color = ["#10B981", "#F59E0B", "#F97316", "#EF4444", "#F87171"][result["stage"]]
            render_metric_card(f"Stage {result['stage']}", "Severity Stage", color=sev_color)
            render_metric_card(f"{result['confidence']*100:.1f}%", "Confidence Score", color="#00C6FF")
            render_metric_card(f"{result['processing_time_ms']:.0f} ms", "Latency (CPU)", color="#8B5CF6")
            render_metric_card("Live Model", "Inference Mode", color="#10B981")
            
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Visuals Section
        st.markdown('<h3 style="margin-bottom: 0.5rem; font-family: \'Outfit\';">🖼️ Visual Attention Mapping (Grad-CAM)</h3>', unsafe_allow_html=True)
        
        if view_mode == "Side-by-Side":
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                st.markdown('<div class="image-container animate-in">', unsafe_allow_html=True)
                st.image(original, use_container_width=True)
                render_image_with_label("Patient Fundus Image")
                st.markdown('</div>', unsafe_allow_html=True)
            with col_v2:
                st.markdown('<div class="image-container animate-in">', unsafe_allow_html=True)
                if result.get("gradcam_image"):
                    cam_img = decode_base64_image(result["gradcam_image"])
                    st.image(cam_img, use_container_width=True)
                    render_image_with_label("Grad-CAM Heatmap overlay (AI Saliency)")
                else:
                    st.info("Grad-CAM heatmap not available.")
                st.markdown('</div>', unsafe_allow_html=True)
                
        elif view_mode == "Original Only":
            col_vo1, col_vo2, col_vo3 = st.columns([1, 3, 1])
            with col_vo2:
                st.markdown('<div class="image-container animate-in">', unsafe_allow_html=True)
                st.image(original, use_container_width=True)
                render_image_with_label("Patient Fundus Image")
                st.markdown('</div>', unsafe_allow_html=True)
                
        elif view_mode == "Attention Heatmap Only":
            col_vh1, col_vh2, col_vh3 = st.columns([1, 3, 1])
            with col_vh2:
                st.markdown('<div class="image-container animate-in">', unsafe_allow_html=True)
                if result.get("gradcam_image"):
                    cam_img = decode_base64_image(result["gradcam_image"])
                    st.image(cam_img, use_container_width=True)
                    render_image_with_label("Grad-CAM Heatmap overlay")
                else:
                    st.info("Grad-CAM heatmap not available.")
                st.markdown('</div>', unsafe_allow_html=True)

        # Probability distribution chart
        render_probability_chart(result["all_probabilities"], result["stage"])

        # Printable report generation
        st.markdown("---")
        st.markdown('<h3 style="margin-bottom: 0.5rem; font-family: \'Outfit\';">🖨️ Export Clinical Consultation Report</h3>', unsafe_allow_html=True)
        st.markdown(
            "Generate a formal, high-resolution diagnostic screening report for the patient. "
            "Clicking the print button opens the browser print/save layout configured strictly to paper size."
        )
        
        # Compile patient metadata
        p_info = {
            "name": st.session_state.p_name,
            "id": st.session_state.p_id,
            "age": st.session_state.p_age,
            "gender": st.session_state.p_gender
        }
        
        # Prepare base64 images for printing
        orig_b64 = pil_to_base64(original)
        cam_b64 = result.get("gradcam_image", "")
        
        # Draw the report preview in the dashboard
        render_printable_report(p_info, result, orig_b64, cam_b64)
        
        # Print Button execution
        st.markdown('<div class="print-btn-container no-print" style="margin-top:15px; display:flex; justify-content:center;">', unsafe_allow_html=True)
        html(
            """
            <script>
            function triggerPrint() {
                window.parent.print();
            }
            </script>
            <button onclick="triggerPrint()" style="
                background: linear-gradient(135deg, #0066FF 0%, #00C6FF 100%);
                color: white;
                border: none;
                border-radius: 30px;
                padding: 12px 30px;
                font-family: 'Outfit', Arial, sans-serif;
                font-weight: 700;
                font-size: 1rem;
                cursor: pointer;
                box-shadow: 0 4px 15px rgba(0, 102, 255, 0.3);
                transition: all 0.2s ease;
                display: inline-flex;
                align-items: center;
                gap: 8px;
            " onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 6px 20px rgba(0, 102, 255, 0.45)';" onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='0 4px 15px rgba(0, 102, 255, 0.3)';">
                🖨️ Open Print & PDF Dialog
            </button>
            """,
            height=60,
        )
        st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Model Performance & Analytics
# ─────────────────────────────────────────────────────────────────────────────
with tab_performance:
    st.markdown('<div class="glass-card animate-in">', unsafe_allow_html=True)
    st.markdown('<h2 style="margin-top:0; font-family:\'Outfit\';">📊 Model Training Analytics</h2>', unsafe_allow_html=True)
    st.markdown(
        "Explore training statistics, validation accuracies, and Cohen's Kappa score metrics from "
        "model training conducted in Kaggle on the APTOS 2019 Blindness Detection dataset."
    )
    
    # Grid of model parameters
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        render_metric_card("EfficientNet-B0", "Model Architecture", color="#00C6FF")
    with col_stat2:
        render_metric_card("0.8442", "Cohen's Quadratic Kappa", color="#10B981")
    with col_stat3:
        render_metric_card("3,662 Fundus Images", "Training Dataset Size", color="#F59E0B")
    with col_stat4:
        render_metric_card("83.1%", "Validation Accuracy", color="#8B5CF6")
    st.markdown('</div>', unsafe_allow_html=True)

    # Training Visualizations
    st.markdown('<div class="glass-card animate-in">', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top:0; font-family:\'Outfit\';">📈 Performance Plots</h3>', unsafe_allow_html=True)
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        curve_path = os.path.join(RESULTS_DIR, "training_curves.png")
        if os.path.exists(curve_path):
            st.image(curve_path, use_container_width=True)
            render_image_with_label("Training & Validation Progress (Loss & Kappa Score)")
        else:
            st.info("Training curve image not found.")
            
    with col_p2:
        matrix_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
        if os.path.exists(matrix_path):
            st.image(matrix_path, use_container_width=True)
            render_image_with_label("Confusion Matrix (Model Validation Set)")
        else:
            st.info("Confusion matrix image not found.")
            
    col_p3, col_p4 = st.columns(2)
    with col_p3:
        dist_path = os.path.join(RESULTS_DIR, "class_distribution.png")
        if os.path.exists(dist_path):
            st.image(dist_path, use_container_width=True)
            render_image_with_label("Class Distribution (APTOS 2019 Dataset)")
        else:
            st.info("Class distribution image not found.")
            
    with col_p4:
        gc_vis_path = os.path.join(RESULTS_DIR, "gradcam_visualization.png")
        if os.path.exists(gc_vis_path):
            st.image(gc_vis_path, use_container_width=True)
            render_image_with_label("Grad-CAM Activation Visualizations across Epochs")
        else:
            st.info("Grad-CAM visualization samples image not found.")
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Clinical Reference Guide
# ─────────────────────────────────────────────────────────────────────────────
with tab_guide:
    st.markdown('<div class="glass-card animate-in">', unsafe_allow_html=True)
    st.markdown('<h2 style="margin-top:0; font-family:\'Outfit\';">📖 Clinician\'s Guide to Diabetic Retinopathy</h2>', unsafe_allow_html=True)
    st.markdown(
        "Diabetic retinopathy (DR) is a microvascular complication of diabetes mellitus. "
        "Deep learning classifiers help locate microaneurysms, hemorrhages, and exudates on the retina."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Detailed pathology sections
    col_ref1, col_ref2 = st.columns(2)
    with col_ref1:
        st.markdown('<div class="glass-card" style="height:100%;">', unsafe_allow_html=True)
        st.markdown("### 🔍 DR Severity Pathology Mapping")
        
        st.markdown(
            f"""
            <ul>
                <li><strong>Stage 0 (No DR)</strong>: No abnormalities. Vascular borders are sharp, and macula and disc are structurally normal.</li>
                <li><strong>Stage 1 (Mild NPDR)</strong>: Small red dots appearing in fundus photography representing capillary microaneurysms.</li>
                <li><strong>Stage 2 (Moderate NPDR)</strong>: Progressive vascular blockages. Microaneurysms occur in clusters, alongside soft exudates (cotton wool spots representing focal retinal ischemia) and hard exudates (lipid deposits).</li>
                <li><strong>Stage 3 (Severe NPDR)</strong>: Broad retinal ischemia characterized by the '4-2-1 rule': severe intraretinal hemorrhages in all 4 quadrants, venous beading in 2+ quadrants, or intraretinal microvascular abnormalities (IRMA) in 1+ quadrants.</li>
                <li><strong>Stage 4 (Proliferative DR)</strong>: Extreme ischemia triggers release of VEGF, stimulating neovascularization (abnormal new vessel growth) on the retina/disc. These thin vessels rupture easily, leading to vitreous hemorrhage and visual loss.</li>
            </ul>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_ref2:
        st.markdown('<div class="glass-card" style="height:100%;">', unsafe_allow_html=True)
        st.markdown("### 🧠 Explainable AI: How Grad-CAM Works")
        st.markdown(
            """
            The dashboard integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to address the 
            "black box" problem of neural network models in clinical medicine.
            
            **How visual maps are generated:**
            1. The input fundus image is fed forward through the **EfficientNet-B0** feature extractor.
            2. The final convolutional layers capture high-level semantic representations (exudate patterns, macular shapes).
            3. During prediction, gradients are tracked back to the final convolutional layer.
            4. Retinal feature maps are weighted by their corresponding gradients to capture which specific 
               pixels influenced the target class output (e.g. Stage 3 Severe NPDR).
            5. The activation values are normalized and mapped as a hot-to-cold thermal scale, overlaid back on the original image.
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)


# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="app-footer no-print">
        <p>
            <strong>RetinaVision AI</strong> v2.0 — Open-Source Diabetic Retinopathy Screening<br>
            <span style="font-size: 0.78rem; color: var(--text-muted);">
                ⚕️ For research and educational purposes only. All clinical results should be verified by a certified ophthalmologist.<br>
                Built with EfficientNet-B0 · ONNX Runtime · FastAPI · Streamlit
            </span>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

