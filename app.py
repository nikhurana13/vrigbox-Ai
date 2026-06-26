"""
VoxBridge AI - Main Streamlit Application
Multi-modal AI Assistant with a premium dark-themed UI.
Supports both real image uploads (with BLIP) and the built-in simulated scenario.
"""

import streamlit as st
import time
import json
from PIL import Image
from io import BytesIO
import base64

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="VoxBridge AI — Multi-modal Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Global Reset ─────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0A0A0F;
    color: #E8E8F0;
}

/* ── App background ───────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0A0A0F 0%, #0D1117 50%, #0A0F1A 100%);
    min-height: 100vh;
}

/* ── Sidebar ──────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1117 0%, #111827 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.2);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #A5B4FC;
}

/* ── Header gradient text ─────────────────── */
.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818CF8 0%, #C084FC 50%, #FB7185 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 0.5rem;
}
.hero-subtitle {
    font-size: 1.1rem;
    color: #9CA3AF;
    font-weight: 400;
    margin-bottom: 2rem;
}

/* ── Cards ─────────────────────────────────── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1rem;
    transition: border-color 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(129, 140, 248, 0.3);
}

/* ── Danger severity badges ───────────────── */
.severity-critical {
    display: inline-block;
    background: linear-gradient(135deg, #FF2D55, #FF6B35);
    color: white;
    padding: 0.4rem 1.2rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    animation: pulse-red 2s infinite;
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(255, 45, 85, 0.4); }
    50% { box-shadow: 0 0 0 12px rgba(255, 45, 85, 0); }
}

.severity-high {
    display: inline-block;
    background: linear-gradient(135deg, #FF6B35, #FF9F1C);
    color: white;
    padding: 0.4rem 1.2rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.severity-medium {
    display: inline-block;
    background: linear-gradient(135deg, #FFD60A, #FF9F1C);
    color: #111;
    padding: 0.4rem 1.2rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.severity-low {
    display: inline-block;
    background: linear-gradient(135deg, #34C759, #30D158);
    color: #111;
    padding: 0.4rem 1.2rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Warning box ──────────────────────────── */
.warning-box {
    background: linear-gradient(135deg, rgba(255,45,85,0.15), rgba(255,107,53,0.10));
    border: 2px solid rgba(255, 45, 85, 0.5);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
    border-left: 6px solid #FF2D55;
}
.warning-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #FF6B8A;
    margin-bottom: 0.5rem;
}

/* ── Action items ─────────────────────────── */
.action-item {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.92rem;
    color: #E8E8F0;
    border-left: 4px solid #818CF8;
    transition: all 0.2s ease;
}
.action-item:hover {
    background: rgba(129, 140, 248, 0.08);
    border-left-color: #C084FC;
    transform: translateX(4px);
}

/* ── Confidence bar ───────────────────────── */
.confidence-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 50px;
    height: 10px;
    overflow: hidden;
    margin: 0.4rem 0;
}
.confidence-bar-fill {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, #818CF8, #C084FC, #FB7185);
    transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ── Probe table ──────────────────────────── */
.probe-row {
    display: flex;
    gap: 1rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding: 0.6rem 0;
    font-size: 0.88rem;
}
.probe-q { color: #9CA3AF; flex: 0 0 40%; }
.probe-a { color: #C4B5FD; flex: 1; font-family: 'JetBrains Mono', monospace; }

/* ── Buttons ──────────────────────────────── */
.stButton button {
    background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
}
.stButton button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.6) !important;
}

/* ── Metrics ──────────────────────────────── */
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    color: #818CF8;
    font-size: 1.4rem !important;
}
[data-testid="stMetricLabel"] {
    color: #9CA3AF !important;
    font-size: 0.8rem !important;
}

/* ── File uploader ────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(129, 140, 248, 0.3) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    background: rgba(99, 102, 241, 0.04) !important;
}

/* ── Tabs ─────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 12px !important;
    padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: #9CA3AF !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
    color: white !important;
}

/* ── Expander ─────────────────────────────── */
details summary { color: #9CA3AF !important; }
details[open] summary { color: #C4B5FD !important; }

/* ── Code blocks ──────────────────────────── */
code {
    font-family: 'JetBrains Mono', monospace !important;
    background: rgba(99,102,241,0.15) !important;
    border-radius: 4px !important;
    padding: 2px 6px !important;
    color: #C4B5FD !important;
}

/* ── Scrollbar ────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(129,140,248,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(129,140,248,0.6); }

/* ── Badge chip ───────────────────────────── */
.chip {
    display: inline-block;
    background: rgba(129, 140, 248, 0.15);
    border: 1px solid rgba(129, 140, 248, 0.3);
    color: #A5B4FC;
    padding: 2px 10px;
    border-radius: 50px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 2px;
}

/* ── Divider ──────────────────────────────── */
hr {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.08);
    margin: 1.5rem 0;
}

/* ── Info row ─────────────────────────────── */
.info-row {
    display: flex;
    gap: 0.5rem;
    align-items: center;
    color: #6B7280;
    font-size: 0.82rem;
    margin: 0.25rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Helper functions ─────────────────────────────────────────────────────────

def pil_to_base64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_severity_badge(severity: str) -> str:
    cls = f"severity-{severity.lower()}"
    return f'<span class="{cls}">{severity}</span>'


def render_confidence_bar(confidence: float) -> str:
    pct = int(confidence * 100)
    return f"""
    <div style='margin: 0.5rem 0;'>
        <div style='display:flex; justify-content:space-between; margin-bottom:4px;'>
            <span style='color:#9CA3AF; font-size:0.82rem;'>Detection Confidence</span>
            <span style='color:#C4B5FD; font-weight:700; font-family:monospace;'>{pct}%</span>
        </div>
        <div class='confidence-bar-bg'>
            <div class='confidence-bar-fill' style='width:{pct}%;'></div>
        </div>
    </div>
    """


def render_results(result: dict):
    """Render the analysis results in a beautiful structured layout."""
    danger = result["danger_analysis"]

    # ── Primary Warning ─────────────────────────────────────────────────────
    st.markdown(f"""
    <div class='warning-box'>
        <div class='warning-title'>{danger.primary_warning}</div>
        <div style='display:flex; gap:1rem; align-items:center; margin-top:0.5rem; flex-wrap:wrap;'>
            {render_severity_badge(danger.severity)}
            <span class='chip'>{danger.icon} {danger.danger_type}</span>
            <span class='chip'>⏱ {result['processing_time_sec']}s</span>
            <span class='chip'>🖥 {result['device_used'].upper()}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(render_confidence_bar(danger.confidence), unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Two-column layout: Explanation + Actions ─────────────────────────────
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("### 📋 Danger Analysis")
        st.markdown(f"""
        <div class='glass-card'>
            <p style='color:#D1D5DB; line-height:1.75; font-size:0.95rem;'>
                {danger.detailed_explanation}
            </p>
        </div>
        """, unsafe_allow_html=True)

        if danger.contributing_factors:
            st.markdown("**🔍 Contributing Factors Detected:**")
            for factor in danger.contributing_factors:
                st.markdown(f"- `{factor}`")

    with col2:
        st.markdown("### 🚨 Immediate Actions Required")
        actions_html = "".join(
            f"<div class='action-item'>{action}</div>"
            for action in danger.immediate_actions
        )
        st.markdown(actions_html, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Expandable technical details ─────────────────────────────────────────
    with st.expander("🔬 Technical Details — Scene Analysis Pipeline", expanded=False):
        t1, t2, t3 = st.tabs(["🖼 Image Caption", "❓ VQA Probes", "📊 Raw JSON"])

        with t1:
            st.markdown("**BLIP Image Caption:**")
            st.markdown(f"""
            <div style='background:rgba(129,140,248,0.1); border:1px solid rgba(129,140,248,0.2);
                        border-radius:10px; padding:1rem; font-family:monospace; color:#C4B5FD; font-size:0.95rem;'>
                "{result['caption']}"
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"**Direct VQA Answer:** `{result['vqa_raw_answer']}`")
            st.markdown(f"**Model:** `{result['model']}`")

        with t2:
            st.markdown("**Multi-probe scene interrogation results:**")
            probes_html = ""
            for q, a in result["scene_probes"].items():
                probes_html += f"""
                <div class='probe-row'>
                    <div class='probe-q'>{q}</div>
                    <div class='probe-a'>{a}</div>
                </div>
                """
            st.markdown(f"<div class='glass-card'>{probes_html}</div>", unsafe_allow_html=True)

        with t3:
            # Serialize result to JSON (excluding non-serializable danger object)
            json_data = {
                "caption": result["caption"],
                "vqa_raw_answer": result["vqa_raw_answer"],
                "danger_analysis": {
                    "severity": danger.severity,
                    "danger_type": danger.danger_type,
                    "confidence": round(danger.confidence, 4),
                    "primary_warning": danger.primary_warning,
                    "contributing_factors": danger.contributing_factors,
                },
                "processing_time_sec": result["processing_time_sec"],
                "device_used": result["device_used"],
                "model": result["model"],
            }
            st.code(json.dumps(json_data, indent=2), language="json")


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:3rem;'>🧠</div>
        <div style='font-size:1.3rem; font-weight:800;
             background:linear-gradient(135deg,#818CF8,#C084FC);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             background-clip:text;'>VoxBridge AI</div>
        <div style='font-size:0.75rem; color:#6B7280; margin-top:4px;'>Multi-modal Safety Assistant</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### ⚙️ Mode Selection")
    mode = st.radio(
        "Analysis Mode",
        ["🎯 Simulated Scenario (Assignment)", "📸 Upload Your Own Image"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.markdown("### 🤖 Model Settings")
    use_live_model = st.toggle(
        "Use Live BLIP Model",
        value=False,
        help="When OFF: uses simulated BLIP outputs (fast, no GPU needed). "
             "When ON: downloads and runs actual BLIP models (~1GB).",
    )
    if use_live_model:
        st.info("⚠️ Live mode requires ~1GB download and GPU/CPU inference. May be slow.")
    else:
        st.success("✅ Using fast simulated mode (no downloads needed)")

    st.markdown("---")

    st.markdown("### 📚 Architecture")
    st.markdown("""
    <div style='font-size:0.82rem; color:#9CA3AF; line-height:1.8;'>
    <b style='color:#A5B4FC;'>Vision Model:</b><br>
    BLIP-VQA (Salesforce)<br><br>
    <b style='color:#A5B4FC;'>Caption Model:</b><br>
    BLIP Image Captioning<br><br>
    <b style='color:#A5B4FC;'>Danger Engine:</b><br>
    Multi-probe Classifier<br><br>
    <b style='color:#A5B4FC;'>UI Framework:</b><br>
    Streamlit + Custom CSS
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#4B5563; text-align:center;'>
    Edxso AI Engineer Assignment<br>Level 2 Advanced: Multi-modal AI
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ──────────────────────────────────────────────────────────────

st.markdown("""
<div style='padding: 2rem 0 1rem 0;'>
    <div class='hero-title'>VoxBridge AI</div>
    <div class='hero-subtitle'>
        Multi-modal Safety Intelligence · Analyzing Images + Text for Contextual Danger Detection
    </div>
</div>
""", unsafe_allow_html=True)

# ── Mode: Simulated Scenario ─────────────────────────────────────────────────
if "🎯 Simulated" in mode:
    # Description banner
    st.markdown("""
    <div class='glass-card' style='border-left: 4px solid #6366F1; margin-bottom: 1.5rem;'>
        <div style='color:#A5B4FC; font-weight:700; font-size:1rem; margin-bottom:0.5rem;'>
            🎯 Assignment Simulated Scenario
        </div>
        <div style='color:#D1D5DB; font-size:0.9rem; line-height:1.7;'>
            <b>Simulated Image:</b> "A severely frayed electrical cord lying next to a large puddle 
            of water on a concrete floor."<br>
            <b>Ambiguous Query:</b> "What is the primary danger shown in this image?"
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_img, col_ctrl = st.columns([1.1, 1])

    with col_img:
        st.markdown("### 🖼 Simulated Scene Image")
        from simulated_scenario import SimulatedScenario, create_simulated_image
        sim_image = create_simulated_image()
        st.image(sim_image, caption="Simulated Hazard Scene (Programmatically Generated)", use_container_width=True)

    with col_ctrl:
        st.markdown("### 🔍 Query Input")
        query_text = st.text_area(
            "Ambiguous User Query",
            value="What is the primary danger shown in this image?",
            height=80,
            help="This is the ambiguous query from the assignment spec.",
        )
        st.markdown("""
        <div style='background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
             border-radius:10px; padding:1rem; margin: 0.5rem 0;'>
            <div style='color:#A5B4FC; font-size:0.82rem; font-weight:600; margin-bottom:0.5rem;'>
                Pipeline Preview
            </div>
            <div style='font-size:0.8rem; color:#9CA3AF; line-height:1.8;'>
                ① Image → BLIP Caption<br>
                ② Query + Image → BLIP VQA<br>
                ③ Multi-probe Scene Interrogation<br>
                ④ Danger Classifier → Severity Score<br>
                ⑤ Structured Warning Output
            </div>
        </div>
        """, unsafe_allow_html=True)

        analyze_btn = st.button("🚀 Analyze Scene", use_container_width=True)

    if analyze_btn:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("## 🧠 Analysis Results")

        with st.spinner("Running multi-modal analysis pipeline..."):
            if use_live_model:
                # Run actual BLIP inference
                from multimodal_engine import MultiModalEngine

                @st.cache_resource(show_spinner=False)
                def get_engine():
                    engine = MultiModalEngine()
                    return engine

                engine = get_engine()

                progress_bar = st.progress(0.0, text="Initializing models...")

                def update_progress(msg, val):
                    progress_bar.progress(val, text=msg)

                engine.load_models(progress_callback=update_progress)
                progress_bar.empty()

                result = engine.analyze(sim_image, query_text)
            else:
                # Simulated mode — instant results
                from simulated_scenario import SimulatedScenario
                from multimodal_engine import MultiModalEngine
                engine = MultiModalEngine.__new__(MultiModalEngine)
                from danger_classifier import DangerClassifier
                engine.danger_classifier = DangerClassifier()
                scenario = SimulatedScenario()
                result = scenario.run_analysis(engine)
                time.sleep(0.8)  # Small delay for realism

        render_results(result)

        # Success message
        st.success(
            f"✅ Analysis complete. Detected: **{result['danger_analysis'].danger_type}** "
            f"with **{int(result['danger_analysis'].confidence * 100)}% confidence**."
        )

# ── Mode: Upload Image ───────────────────────────────────────────────────────
else:
    st.markdown("### 📤 Upload an Image for Analysis")

    col_up, col_q = st.columns([1, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col_q:
        st.markdown("### 🔍 Your Query")
        user_query = st.text_area(
            "Query",
            placeholder="e.g., What is the primary danger shown in this image?",
            height=120,
            label_visibility="collapsed",
        )
        st.markdown("""
        <div style='font-size:0.82rem; color:#9CA3AF; margin: 0.5rem 0;'>
        💡 Try ambiguous, open-ended questions — the assistant infers context!
        </div>
        """, unsafe_allow_html=True)
        run_btn = st.button("🚀 Analyze Image", use_container_width=True, disabled=not (uploaded_file and user_query))

    if uploaded_file and user_query and run_btn:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("## 🧠 Analysis Results")

        with st.spinner("Running multi-modal analysis..."):
            if use_live_model:
                from multimodal_engine import MultiModalEngine

                @st.cache_resource(show_spinner=False)
                def get_engine_live():
                    return MultiModalEngine()

                engine = get_engine_live()
                progress_bar = st.progress(0.0, "Loading models...")

                def upd(msg, val):
                    progress_bar.progress(val, text=msg)

                engine.load_models(progress_callback=upd)
                progress_bar.empty()
                result = engine.analyze(image, user_query)
            else:
                # Simulated mode with custom query
                from danger_classifier import DangerClassifier
                dc = DangerClassifier()
                # Inject a generic caption for demo
                simulated_caption = "objects on a floor"
                simulated_vqa = "potential hazard in the scene"
                probes = {
                    "What objects are visible?": "various objects",
                    "Is there any water?": "possibly",
                    "Is there electrical equipment?": "possibly",
                    "What hazards can you see?": user_query.lower(),
                    "Is this safe?": "uncertain",
                    "What is on the floor?": "objects",
                }
                danger = dc.classify(simulated_caption, simulated_vqa, probes, user_query)
                result = {
                    "caption": simulated_caption,
                    "vqa_raw_answer": simulated_vqa,
                    "scene_probes": probes,
                    "danger_analysis": danger,
                    "processing_time_sec": 0.6,
                    "device_used": "simulated",
                    "model": "BLIP (Simulated Mode)",
                }
                time.sleep(0.5)

        render_results(result)
        st.success("✅ Analysis complete!")

    elif not uploaded_file:
        st.markdown("""
        <div style='text-align:center; padding:3rem; color:#4B5563;'>
            <div style='font-size:4rem; margin-bottom:1rem;'>🖼</div>
            <div style='font-size:1.1rem;'>Upload an image to begin analysis</div>
            <div style='font-size:0.85rem; margin-top:0.5rem;'>
                Supports JPG, PNG, WebP, BMP
            </div>
        </div>
        """, unsafe_allow_html=True)
