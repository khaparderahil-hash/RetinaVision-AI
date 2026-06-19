"""
Reusable UI components for the Streamlit Telemedicine AI frontend.

Each function renders a styled HTML component using st.markdown()
with unsafe_allow_html=True to leverage the custom CSS from styles.py.
"""

import streamlit as st

# ── Severity medical configuration ───────────────────────────────────────────
SEVERITY_CONFIG = {
    0: {
        "label": "No Diabetic Retinopathy",
        "icon": "🛡️",
        "color": "#10B981",
        "description": "Healthy retinal appearance. No signs of microaneurysms, hemorrhages, or exudates.",
        "clinician_note": "Normal screening result. Recommend regular annual screening and continued routine diabetic monitoring.",
        "urgency": "Low - Routine screening",
    },
    1: {
        "label": "Mild Nonproliferative DR",
        "icon": "🔍",
        "color": "#F59E0B",
        "description": "Presence of microaneurysms only (small bulge areas in retina blood vessels).",
        "clinician_note": "Early-stage microvascular changes. Recommend tight blood glucose, blood pressure, and lipid control. Rescreen in 6–12 months.",
        "urgency": "Moderate - Clinical monitoring",
    },
    2: {
        "label": "Moderate Nonproliferative DR",
        "icon": "⚠️",
        "color": "#F97316",
        "description": "More advanced vascular damage, including cotton wool spots, hemorrhages, and microaneurysms.",
        "clinician_note": "Significant microvascular damage. Recommend referral to a specialist for baseline assessment. Re-examine in 4–6 months.",
        "urgency": "Moderate-High - Referral recommended",
    },
    3: {
        "label": "Severe Nonproliferative DR",
        "icon": "🚨",
        "color": "#EF4444",
        "description": "Widespread retinal hemorrhages, venous beading, and intraretinal microvascular abnormalities (IRMA).",
        "clinician_note": "Critical pre-proliferative stage. High risk of progression. Prompt referral to a retina specialist (within 2–4 weeks) is indicated.",
        "urgency": "High - Urgent referral required",
    },
    4: {
        "label": "Proliferative DR",
        "icon": "☣️",
        "color": "#B91C1C",
        "description": "Neovascularization (growth of abnormal new blood vessels) and/or vitreous/preretinal hemorrhage.",
        "clinician_note": "Severe sight-threatening disease. Immediate referral to a retina specialist for potential laser photocoagulation or anti-VEGF therapy (within 24–48 hours).",
        "urgency": "Critical - Immediate intervention required",
    },
}


def render_header(is_connected: bool = False):
    """Render the application header banner with dynamic backend status."""
    if is_connected:
        status_html = '<span class="status-badge status-online"><span class="status-dot online"></span>Model Loaded</span>'
    else:
        status_html = '<span class="status-badge status-offline"><span class="status-dot offline"></span>Offline</span>'

    st.markdown(
        f"""
        <div class="header-banner animate-in">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1>🔬 RetinaVision AI</h1>
                    <p>Clinical-Grade Diabetic Retinopathy Screening Dashboard</p>
                </div>
                <div>
                    {status_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_severity_badge(stage: int, confidence: float):
    """Render a large, color-coded severity badge with clinical notes and urgency metrics."""
    config = SEVERITY_CONFIG.get(stage, SEVERITY_CONFIG[0])

    st.markdown(
        f"""
        <div class="animate-in">
            <div class="severity-badge stage-{stage}">
                <span class="severity-icon">{config['icon']}</span>
                <div style="flex-grow: 1;">
                    <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.8; margin-bottom: 2px;">
                        Prediction Analysis
                    </div>
                    <div style="font-size: 1.5rem; font-weight: 800; line-height: 1.1;">
                        {config['label']} (Stage {stage})
                    </div>
                    <div style="font-size: 0.95rem; font-weight: 400; opacity: 0.9; margin-top: 8px; line-height: 1.4;">
                        {config['description']}
                    </div>
                </div>
            </div>
            
            <div class="clinical-guidance">
                <div style="display: flex; justify-content: space-between; border-bottom: 1px solid rgba(255,255,255,0.06); padding-bottom: 8px; margin-bottom: 8px;">
                    <span style="font-weight: 700; color: var(--text-primary);">🩺 Clinician Guidance Notes</span>
                    <span style="font-weight: 700; color: {config['color']}; text-transform: uppercase; font-size: 0.82rem; letter-spacing: 0.05em;">
                        Urgency: {config['urgency']}
                    </span>
                </div>
                <div>
                    {config['clinician_note']}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_bar(confidence: float, stage: int):
    """Render an animated confidence progress bar."""
    config = SEVERITY_CONFIG.get(stage, SEVERITY_CONFIG[0])
    color = config["color"]
    pct = confidence * 100

    # Determine lighter shade for gradient styling
    lighter = {
        "#10B981": "#34D399",
        "#F59E0B": "#FBBF24",
        "#F97316": "#FB923C",
        "#EF4444": "#F87171",
        "#B91C1C": "#EF4444",
    }.get(color, color)

    glow_alpha = "0.3"

    st.markdown(
        f"""
        <div class="confidence-container animate-in">
            <div class="confidence-label">
                <span class="confidence-label-text">Model Confidence Score</span>
                <span class="confidence-value">{pct:.1f}%</span>
            </div>
            <div class="confidence-bar-bg">
                <div class="confidence-bar-fill"
                     style="width: {pct}%;
                            --bar-color: {color};
                            --bar-color-light: {lighter};
                            --bar-glow: {color}{glow_alpha.replace('.', '')};">
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(probabilities: dict, predicted_class: int):
    """Render custom-designed HTML horizontal probability bars for all 5 classes."""
    colors = {
        "No DR": "#10B981",
        "Mild": "#F59E0B",
        "Moderate": "#F97316",
        "Severe": "#EF4444",
        "Proliferative": "#B91C1C",
    }

    class_names_ordered = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

    # Build the HTML for each bar
    bars_html = ""
    for i, name in enumerate(class_names_ordered):
        prob = probabilities.get(name, 0.0)
        pct = prob * 100
        color = colors.get(name, "#0066FF")
        is_active = "active" if i == predicted_class else ""

        bars_html += f"""
        <div class="custom-prob-row {is_active}">
            <span class="custom-prob-label">{name}</span>
            <div class="custom-prob-bar-bg">
                <div class="custom-prob-bar-fill"
                     style="width: {pct}%; background: {color};">
                </div>
            </div>
            <span class="custom-prob-value">{pct:.1f}%</span>
        </div>
        """

    st.markdown(
        f"""
        <div class="glass-card animate-in">
            <div class="sample-gallery-title">📊 Probability Distribution</div>
            <div class="custom-prob-chart">
                {bars_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(value: str, label: str, color: str = "#FFFFFF"):
    """Render a small metric card (used in a grid)."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {color};">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_image_with_label(label: str):
    """Render a label below an st.image() call."""
    st.markdown(
        f'<div class="image-label">{label}</div>',
        unsafe_allow_html=True,
    )


def render_history_item(filename: str, stage: int, confidence: float, timestamp: str):
    """Render a single history list item."""
    config = SEVERITY_CONFIG.get(stage, SEVERITY_CONFIG[0])

    st.markdown(
        f"""
        <div class="history-item">
            <span class="history-filename" title="{filename}">{filename}</span>
            <span class="history-result" style="color: {config['color']};">
                {config['icon']} {config['label'].split()[0]} ({confidence:.0%})
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_placeholder():
    """Render a styled upload area placeholder."""
    st.markdown(
        """
        <div class="upload-area">
            <div class="upload-icon">👁️</div>
            <h3 style="color: var(--text-primary); font-weight: 700; margin-bottom: 0.5rem; font-size: 1.25rem;">
                Scan Retinal Image
            </h3>
            <p style="color: var(--text-secondary); font-size: 0.95rem; line-height: 1.5; margin: 0 auto; max-width: 420px;">
                Drag and drop a patient retinal fundus scan here, or click to browse local files.<br>
                <span style="font-size: 0.8rem; color: var(--text-muted);">Supports: JPG, PNG, BMP, TIFF, WebP (Max 20MB)</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_about():
    """Render the sidebar 'About' section."""
    st.markdown("---")
    st.markdown("### ℹ️ Diagnostics Info")
    st.markdown(
        """
        **RetinaVision AI** analyzes high-resolution fundus photography to diagnose Diabetic Retinopathy.
        
        Using **Explainable AI (Grad-CAM)**, the system highlights visual features (microaneurysms, exudates, hemorrhages) to support physician analysis.
        """
    )
    st.markdown("---")
    st.markdown("### 📉 Severity Levels")
    for stage, cfg in SEVERITY_CONFIG.items():
        st.markdown(
            f'<div style="margin-bottom: 4px; font-size: 0.85rem;">'
            f'<span style="color:{cfg["color"]}; font-weight: 700;">'
            f'{cfg["icon"]} Stage {stage}:</span> '
            f'<span style="color:var(--text-secondary);">{cfg["label"].split()[0]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
