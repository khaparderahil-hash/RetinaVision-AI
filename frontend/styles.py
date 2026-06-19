"""
Custom CSS styles for the Streamlit Telemedicine AI frontend.

Implements a premium dark medical theme with:
    - Deep space-blue gradient background
    - Medical-blue and neon cyan accents
    - Glassmorphism 2.0 card effects
    - Capsule segment styling for Streamlit tabs
    - Color-coded severity badges and clinician warnings
    - Google Fonts: Outfit (Titles) and Inter (Body)
    - Custom printing layout for clinician reports
"""


def get_main_css() -> str:
    """Return the complete custom CSS for the Streamlit app."""
    return """
    <style>
        /* ── Google Font Import ─────────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@300;400;500;600;700;800;900&display=swap');

        /* ── Root Variables ─────────────────────────────────────────── */
        :root {
            --bg-primary: #060913;
            --bg-secondary: #0b0f19;
            --bg-card: rgba(13, 20, 38, 0.65);
            --bg-card-hover: rgba(18, 27, 51, 0.85);
            --border-subtle: rgba(255, 255, 255, 0.05);
            --border-glow: rgba(0, 229, 255, 0.35);
            --text-primary: #F9FAFB;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
            --accent-blue: #0066FF;
            --accent-blue-light: #00C6FF;
            --accent-blue-glow: rgba(0, 102, 255, 0.2);
            --accent-cyan: #00F2FE;
            --severity-0: #10B981;
            --severity-1: #F59E0B;
            --severity-2: #F97316;
            --severity-3: #EF4444;
            --severity-4: #B91C1C;
            --glass-bg: rgba(255, 255, 255, 0.02);
            --glass-border: rgba(255, 255, 255, 0.06);
            --shadow-card: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            --shadow-glow: 0 0 25px rgba(0, 242, 254, 0.15);
            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 18px;
            --radius-xl: 24px;
            --transition-fast: 0.2s cubic-bezier(0.16, 1, 0.3, 1);
            --transition-normal: 0.4s cubic-bezier(0.16, 1, 0.3, 1);
            --transition-slow: 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* ── Global Overrides ───────────────────────────────────────── */
        .stApp {
            background: radial-gradient(circle at 50% 0%, #0c1630 0%, #060913 70%) !important;
            font-family: 'Inter', sans-serif !important;
            color: var(--text-primary) !important;
        }

        .stApp > header {
            background: transparent !important;
        }

        /* Main container padding */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 3rem !important;
            max-width: 1280px !important;
        }

        /* ── Custom Capsule Tab bar (Streamlit Tabs) ────────────────── */
        div[data-baseweb="tab-list"] {
            background-color: rgba(13, 20, 38, 0.7) !important;
            padding: 8px !important;
            border-radius: 30px !important;
            border: 1px solid var(--glass-border) !important;
            margin-bottom: 2rem !important;
            gap: 6px !important;
            box-shadow: var(--shadow-card) !important;
            display: inline-flex !important;
        }

        button[data-baseweb="tab"] {
            background-color: transparent !important;
            border: none !important;
            color: var(--text-secondary) !important;
            font-family: 'Outfit', sans-serif !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            padding: 8px 24px !important;
            border-radius: 20px !important;
            transition: all var(--transition-fast) !important;
            height: auto !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, var(--accent-blue) 0%, var(--accent-blue-light) 100%) !important;
            color: white !important;
            box-shadow: 0 4px 15px rgba(0, 102, 255, 0.35) !important;
        }

        button[data-baseweb="tab"]:hover {
            color: var(--text-primary) !important;
            background-color: rgba(255, 255, 255, 0.04) !important;
        }
        
        button[data-baseweb="tab"]:focus {
            outline: none !important;
        }
        
        div[data-testid="stTabPanel"] {
            background: transparent !important;
            padding: 0 !important;
            border: none !important;
        }

        /* ── Sidebar ────────────────────────────────────────────────── */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090e1c 0%, #05070e 100%) !important;
            border-right: 1px solid var(--border-subtle) !important;
            box-shadow: 4px 0 24px rgba(0,0,0,0.5) !important;
        }

        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown li {
            color: var(--text-secondary) !important;
            font-size: 0.9rem !important;
            line-height: 1.5;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            font-family: 'Outfit', sans-serif !important;
            color: var(--text-primary) !important;
        }

        /* ── Typography ─────────────────────────────────────────────── */
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif !important;
            color: var(--text-primary) !important;
            letter-spacing: -0.01em !important;
        }

        h1 {
            font-weight: 800 !important;
            background: linear-gradient(135deg, #FFFFFF 30%, #a5c7f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        p, span, li, label, div {
            font-family: 'Inter', sans-serif !important;
        }

        /* ── Glass Card ─────────────────────────────────────────────── */
        .glass-card {
            background: var(--bg-card);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-lg);
            padding: 2rem 2.2rem;
            margin-bottom: 1.5rem;
            box-shadow: var(--shadow-card);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            transition: transform var(--transition-normal), border-color var(--transition-normal), box-shadow var(--transition-normal);
        }

        .glass-card:hover {
            transform: translateY(-2px);
            border-color: var(--border-glow);
            box-shadow: var(--shadow-card), var(--shadow-glow);
        }

        /* ── Header Banner ──────────────────────────────────────────── */
        .header-banner {
            background: linear-gradient(135deg, #091024 0%, #151c36 50%, #091024 100%);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl);
            padding: 2.2rem 2.8rem;
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
            box-shadow: var(--shadow-card);
        }

        .header-banner::before {
            content: '';
            position: absolute;
            top: -50%;
            right: -10%;
            width: 450px;
            height: 450px;
            background: radial-gradient(circle, rgba(0, 242, 254, 0.12) 0%, transparent 70%);
            pointer-events: none;
        }

        .header-banner h1 {
            font-size: 2.5rem !important;
            margin-bottom: 0.4rem !important;
            font-weight: 800 !important;
        }

        .header-banner p {
            color: var(--text-secondary) !important;
            font-size: 1.1rem !important;
            font-weight: 400 !important;
            margin: 0 !important;
        }

        /* ── Status Badge ───────────────────────────────────────────── */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 16px;
            border-radius: 50px;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }

        .status-online {
            background: rgba(16, 185, 129, 0.1);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.25);
            box-shadow: 0 0 15px rgba(16, 185, 129, 0.1);
        }

        .status-offline {
            background: rgba(239, 68, 68, 0.1);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.25);
            box-shadow: 0 0 15px rgba(239, 68, 68, 0.1);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            animation: pulse-dot 1.8s ease-in-out infinite;
        }

        .status-dot.online { background: #10B981; box-shadow: 0 0 8px #10B981; }
        .status-dot.offline { background: #EF4444; box-shadow: 0 0 8px #EF4444; }

        @keyframes pulse-dot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.4; transform: scale(0.8); }
        }

        /* ── Severity Badge ─────────────────────────────────────────── */
        .severity-badge {
            display: flex;
            align-items: center;
            gap: 18px;
            padding: 1.6rem 2.2rem;
            border-radius: var(--radius-lg);
            font-size: 1.4rem;
            font-weight: 800;
            margin: 0.5rem 0 1rem 0;
            border: 1px solid transparent;
            box-shadow: var(--shadow-card);
        }

        .severity-badge.stage-0 {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(16, 185, 129, 0.03) 100%);
            color: #10B981;
            border-color: rgba(16, 185, 129, 0.35);
        }

        .severity-badge.stage-1 {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(245, 158, 11, 0.03) 100%);
            color: #F59E0B;
            border-color: rgba(245, 158, 11, 0.35);
        }

        .severity-badge.stage-2 {
            background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(249, 115, 22, 0.03) 100%);
            color: #F97316;
            border-color: rgba(249, 115, 22, 0.35);
        }

        .severity-badge.stage-3 {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(239, 68, 68, 0.03) 100%);
            color: #EF4444;
            border-color: rgba(239, 68, 68, 0.35);
        }

        .severity-badge.stage-4 {
            background: linear-gradient(135deg, rgba(185, 28, 28, 0.22) 0%, rgba(185, 28, 28, 0.05) 100%);
            color: #F87171;
            border-color: rgba(185, 28, 28, 0.45);
        }

        .severity-icon {
            font-size: 2.2rem;
        }

        /* ── Clinician Guidance Box ──────────────────────────────────── */
        .clinical-guidance {
            margin-top: 1rem;
            padding: 1.2rem 1.6rem;
            border-radius: var(--radius-md);
            font-size: 0.92rem;
            line-height: 1.6;
            border: 1px solid rgba(255, 255, 255, 0.05);
            background: rgba(255, 255, 255, 0.02);
            color: var(--text-secondary);
        }
        
        .clinical-guidance h4 {
            margin-top: 0 !important;
            margin-bottom: 0.5rem !important;
            font-size: 1.05rem !important;
            font-weight: 700 !important;
        }

        /* ── Confidence Bar ─────────────────────────────────────────── */
        .confidence-container {
            margin: 1.4rem 0;
        }

        .confidence-label {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }

        .confidence-label-text {
            color: var(--text-secondary);
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .confidence-value {
            font-size: 1.25rem;
            font-weight: 800;
            color: var(--text-primary);
            font-family: 'Outfit', sans-serif;
        }

        .confidence-bar-bg {
            width: 100%;
            height: 12px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.03);
        }

        .confidence-bar-fill {
            height: 100%;
            border-radius: 10px;
            transition: width 1.5s cubic-bezier(0.22, 1, 0.36, 1);
            background: linear-gradient(90deg, var(--bar-color) 0%, var(--bar-color-light) 100%);
            box-shadow: 0 0 16px var(--bar-glow);
            position: relative;
        }

        .confidence-bar-fill::after {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.15) 50%, rgba(255,255,255,0) 100%);
            animation: bar-glow-shimmer 2.5s infinite linear;
        }

        @keyframes bar-glow-shimmer {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(100%); }
        }

        /* ── Custom HTML Probability Bars ───────────────────────────── */
        .custom-prob-chart {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .custom-prob-row {
            display: grid;
            grid-template-columns: 110px 1fr 65px;
            align-items: center;
            gap: 16px;
            padding: 8px 12px;
            border-radius: var(--radius-sm);
            background: rgba(255,255,255,0.01);
            border: 1px solid transparent;
            transition: all var(--transition-fast);
        }

        .custom-prob-row:hover {
            background: rgba(255,255,255,0.03);
            border-color: rgba(255,255,255,0.04);
        }

        .custom-prob-row.active {
            background: rgba(0, 102, 255, 0.07);
            border-color: rgba(0, 102, 255, 0.2);
        }

        .custom-prob-label {
            font-size: 0.9rem;
            font-weight: 500;
            color: var(--text-secondary);
            text-align: right;
        }

        .custom-prob-row.active .custom-prob-label {
            color: var(--text-primary);
            font-weight: 700;
        }

        .custom-prob-bar-bg {
            height: 10px;
            background: rgba(255,255,255,0.04);
            border-radius: 6px;
            overflow: hidden;
            position: relative;
        }

        .custom-prob-bar-fill {
            height: 100%;
            border-radius: 6px;
            transition: width 1s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .custom-prob-value {
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--text-muted);
            font-variant-numeric: tabular-nums;
        }

        .custom-prob-row.active .custom-prob-value {
            color: var(--text-primary);
            font-weight: 700;
        }

        /* ── Clickable Sample Gallery ────────────────────────────────── */
        .sample-gallery-title {
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-secondary);
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .sample-gallery {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 12px;
            margin-bottom: 1.5rem;
        }

        /* ── Image Containers ───────────────────────────────────────── */
        .image-container {
            border-radius: var(--radius-md);
            overflow: hidden;
            border: 1px solid var(--glass-border);
            box-shadow: var(--shadow-card);
            position: relative;
            background: #000;
        }

        .image-container img {
            width: 100%;
            height: auto;
            display: block;
            transition: transform var(--transition-normal);
        }
        
        .image-container:hover img {
            transform: scale(1.02);
        }

        .image-label {
            text-align: center;
            padding: 10px 14px;
            background: linear-gradient(180deg, rgba(0, 0, 0, 0.4) 0%, rgba(0, 0, 0, 0.8) 100%);
            border-top: 1px solid var(--glass-border);
            color: var(--text-secondary);
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        /* ── Metric Cards Grid ──────────────────────────────────────── */
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 14px;
        }

        .metric-card {
            background: var(--bg-card);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-md);
            padding: 1.4rem 1.2rem;
            text-align: center;
            box-shadow: var(--shadow-card);
            transition: all var(--transition-fast);
        }

        .metric-card:hover {
            border-color: rgba(255, 255, 255, 0.15);
            transform: translateY(-2px);
        }

        .metric-value {
            font-size: 1.8rem;
            font-weight: 800;
            color: var(--text-primary);
            line-height: 1.2;
            font-family: 'Outfit', sans-serif;
        }

        .metric-label {
            font-size: 0.75rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-top: 6px;
            font-weight: 600;
        }

        /* ── History Table ───────────────────────────────────────────── */
        .history-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            border-radius: var(--radius-md);
            margin-bottom: 8px;
            background: rgba(255, 255, 255, 0.015);
            border: 1px solid transparent;
            transition: all var(--transition-fast);
        }

        .history-item:hover {
            background: rgba(255, 255, 255, 0.04);
            border-color: var(--glass-border);
            transform: translateX(2px);
        }

        .history-filename {
            color: var(--text-secondary);
            font-size: 0.85rem;
            font-weight: 600;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 140px;
        }

        .history-result {
            font-size: 0.82rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 4px;
        }

        /* ── Streamlit File Uploader styling ────────────────────────── */
        [data-testid="stFileUploader"] {
            border: 2px dashed rgba(255, 255, 255, 0.1) !important;
            border-radius: var(--radius-lg) !important;
            padding: 1rem !important;
            background: rgba(255, 255, 255, 0.01) !important;
            transition: all var(--transition-normal) !important;
        }

        [data-testid="stFileUploader"]:hover {
            border-color: var(--accent-cyan) !important;
            background: rgba(0, 242, 254, 0.03) !important;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: transparent !important;
            border: none !important;
        }

        /* Streamlit Buttons styling */
        .stButton > button {
            background: linear-gradient(135deg, var(--accent-blue) 0%, var(--accent-blue-light) 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 30px !important;
            padding: 0.75rem 2.2rem !important;
            font-family: 'Outfit', sans-serif !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            letter-spacing: 0.02em !important;
            transition: all var(--transition-fast) !important;
            box-shadow: 0 4px 15px rgba(0, 102, 255, 0.3) !important;
            width: auto !important;
        }

        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 22px rgba(0, 102, 255, 0.45) !important;
            background: linear-gradient(135deg, var(--accent-blue) 20%, var(--accent-cyan) 100%) !important;
        }

        .stButton > button:active {
            transform: translateY(0) !important;
        }

        /* Secondary Button (Clear History, Print etc) */
        div.stButton button[key*="clear"], div.stButton button[key*="print"], .print-btn-container button {
            background: rgba(255, 255, 255, 0.04) !important;
            border: 1px solid var(--glass-border) !important;
            color: var(--text-primary) !important;
            box-shadow: none !important;
        }
        
        div.stButton button[key*="clear"]:hover, div.stButton button[key*="print"]:hover, .print-btn-container button:hover {
            background: rgba(255, 255, 255, 0.08) !important;
            border-color: rgba(255, 255, 255, 0.2) !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
        }

        /* Dividers */
        hr {
            border-color: var(--border-subtle) !important;
            margin: 2rem 0 !important;
        }

        /* ── Scrollbar ──────────────────────────────────────────────── */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: var(--bg-primary);
        }

        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.08);
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.18);
        }

        /* ── Footer ─────────────────────────────────────────────────── */
        .app-footer {
            text-align: center;
            padding: 3rem 0 1.5rem;
            color: var(--text-muted);
            font-size: 0.85rem;
            line-height: 1.6;
        }

        .app-footer a {
            color: var(--accent-blue-light);
            text-decoration: none;
        }

        /* Hide Streamlit default components */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* ── ANIMATIONS ─────────────────────────────────────────────── */
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(15px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .animate-in {
            animation: fadeInUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        /* Upload Area with scan-line effect */
        .upload-area {
            text-align: center;
            padding: 3rem 2rem;
            border-radius: var(--radius-lg);
            border: 2px dashed rgba(0, 242, 254, 0.15);
            background: linear-gradient(180deg, rgba(0, 102, 255, 0.03) 0%, rgba(0, 242, 254, 0.02) 100%);
            position: relative;
            overflow: hidden;
            transition: all var(--transition-normal);
        }

        .upload-area:hover {
            border-color: rgba(0, 242, 254, 0.35);
            background: linear-gradient(180deg, rgba(0, 102, 255, 0.06) 0%, rgba(0, 242, 254, 0.04) 100%);
        }

        .upload-area::before {
            content: '';
            position: absolute;
            top: -100%;
            left: 0;
            right: 0;
            height: 100%;
            background: linear-gradient(180deg, transparent 0%, rgba(0, 242, 254, 0.04) 50%, transparent 100%);
            animation: scanLine 3s ease-in-out infinite;
            pointer-events: none;
        }

        @keyframes scanLine {
            0% { top: -100%; }
            50% { top: 100%; }
            100% { top: -100%; }
        }

        .upload-icon {
            font-size: 3rem;
            display: inline-block;
            margin-bottom: 0.5rem;
            animation: floatIcon 3s ease-in-out infinite;
        }

        @keyframes floatIcon {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-8px); }
        }


        /* ── PRINT STYLESHEET (For Clinician Report PDF) ─────────────── */
        @media print {
            body, .stApp {
                background: #FFFFFF !important;
                color: #111827 !important;
                font-family: 'Inter', Arial, sans-serif !important;
            }
            
            /* Hide UI controls during print */
            section[data-testid="stSidebar"],
            div[data-baseweb="tab-list"],
            button,
            .no-print,
            [data-testid="stFileUploader"],
            .app-footer,
            hr {
                display: none !important;
            }
            
            .block-container {
                max-width: 100% !important;
                padding: 1.5cm !important;
            }
            
            /* Setup report formatting */
            .print-report-container {
                display: block !important;
                color: #111827 !important;
            }
            
            .glass-card {
                background: none !important;
                border: 1px solid #E5E7EB !important;
                box-shadow: none !important;
                padding: 1.2rem !important;
                color: #111827 !important;
                page-break-inside: avoid;
            }
            
            .severity-badge {
                border: 1px solid #111827 !important;
                background: #F3F4F6 !important;
                color: #111827 !important;
                box-shadow: none !important;
            }
            
            .custom-prob-row {
                background: none !important;
                border-bottom: 1px solid #E5E7EB !important;
                color: #111827 !important;
            }
            
            .custom-prob-bar-bg {
                background: #E5E7EB !important;
            }
            
            .custom-prob-bar-fill {
                background: #4B5563 !important;
            }
            
            .custom-prob-value, .custom-prob-label {
                color: #111827 !important;
            }
        }
    </style>
    """
