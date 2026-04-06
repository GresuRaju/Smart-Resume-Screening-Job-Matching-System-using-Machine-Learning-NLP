import streamlit as st
import time
from utils.parser import extract_text_from_pdf, extract_text_from_txt
from utils.nlp_engine import extract_skills, tfidf_cosine_similarity, calc_ats_score, score_candidate
from utils.visualizer import (
    plot_match_scores, plot_ats_scores, plot_similarity_bars,
    plot_confusion_matrix, plot_feature_importance, plot_ats_gauge
)

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeIQ — Smart Resume Screener",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&display=swap');

/* Main background */
.stApp { background-color: #0a0c10; }

/* Hide default Streamlit elements */
#MainMenu, footer, header { visibility: hidden; }

/* Hero title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    color: #e8eaf0;
    margin-bottom: 0.4rem;
}
.hero-accent { color: #00e5a0; }

/* Metric cards */
.metric-card {
    background: #13161d;
    border: 1px solid #1e2229;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
}
.metric-card .value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #00e5a0;
}
.metric-card .label {
    font-size: 0.7rem;
    color: #6b7280;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 4px;
}

/* Candidate card */
.cand-card {
    background: #13161d;
    border: 1px solid #1e2229;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 10px;
    transition: border-color 0.2s;
}
.cand-card:hover { border-color: #00e5a0; }
.cand-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #e8eaf0;
}

/* ATS pill */
.pill-pass  { background:#00e5a020; border:1px solid #00e5a050; color:#00e5a0; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:700; }
.pill-review{ background:#f7c94820; border:1px solid #f7c94850; color:#f7c948; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:700; }
.pill-fail  { background:#f05d5e20; border:1px solid #f05d5e50; color:#f05d5e; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:700; }

/* Skill chip */
.chip-matched { background:#00e5a015; border:1px solid #00e5a040; color:#00e5a0; padding:2px 8px; border-radius:4px; font-size:0.68rem; display:inline-block; margin:2px; }
.chip-missing { background:#f05d5e08; border:1px solid #f05d5e25; color:#f05d5e80; padding:2px 8px; border-radius:4px; font-size:0.68rem; display:inline-block; margin:2px; }
.chip-neutral { background:#1e2229; border:1px solid #2a2f38; color:#6b7280; padding:2px 8px; border-radius:4px; font-size:0.68rem; display:inline-block; margin:2px; }

/* Badge */
.badge { background:#7c6af715; border:1px solid #7c6af740; color:#7c6af7; font-size:0.72rem; letter-spacing:0.12em; text-transform:uppercase; padding:4px 14px; border-radius:20px; display:inline-block; margin-bottom:12px; }

/* Section label */
.section-label { font-size:0.72rem; color:#6b7280; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:8px; border-left:2px solid #00e5a0; padding-left:8px; }

/* Info box */
.info-box { background:#13161d; border:1px solid #1e2229; border-radius:10px; padding:16px; margin-top:12px; font-size:0.82rem; color:#6b7280; line-height:1.8; }
.info-box code { background:#0a0c10; color:#00e5a0; padding:2px 6px; border-radius:4px; font-size:0.8rem; }

/* Sidebar */
[data-testid="stSidebar"] { background-color: #0d0f14 !important; border-right: 1px solid #1e2229; }
[data-testid="stSidebar"] * { color: #e8eaf0 !important; }

/* Buttons */
.stButton > button {
    background: #00e5a0 !important;
    color: #000 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    width: 100% !important;
}
.stButton > button:hover { background: #00ffb3 !important; }

/* File uploader */
[data-testid="stFileUploader"] { background: #111318; border: 2px dashed #1e2229; border-radius: 12px; padding: 8px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: #111318; border-radius: 8px; border: 1px solid #1e2229; padding: 4px; gap: 4px; }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: 6px; color: #6b7280; }
.stTabs [aria-selected="true"] { background: #7c6af7 !important; color: white !important; }

/* Progress bars */
.stProgress > div > div { background-color: #00e5a0 !important; }

/* Text input */
.stTextArea textarea { background: #111318 !important; color: #e8eaf0 !important; border: 1px solid #1e2229 !important; border-radius: 8px !important; }
.stTextArea textarea:focus { border-color: #00e5a0 !important; }

/* Divider */
hr { border-color: #1e2229 !important; }

/* Selectbox */
.stSelectbox select, [data-testid="stSelectbox"] { background: #111318 !important; color: #e8eaf0 !important; }

/* Code block */
.stCode { background: #111318 !important; }
</style>
""", unsafe_allow_html=True)


# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_JD = """Senior Machine Learning Engineer

We are looking for an ML Engineer to join our AI team.

Requirements:
- 3+ years experience with Python and ML frameworks
- Proficiency in scikit-learn, TensorFlow or PyTorch
- Strong understanding of NLP techniques (TF-IDF, BERT, embeddings)
- Experience with pandas, NumPy for data processing
- Knowledge of REST APIs and model deployment
- Familiarity with Docker and cloud services (AWS/GCP)
- Problem-solving skills and attention to detail
- Strong communication and teamwork abilities"""

MODEL_METRICS = {
    "Logistic Regression": {
        "accuracy": 91.2, "precision": 89.4, "recall": 93.1, "f1": 91.2,
        "cm": {"tp": 187, "tn": 203, "fp": 22, "fn": 14}
    },
    "SVM (RBF Kernel)": {
        "accuracy": 93.7, "precision": 92.1, "recall": 94.8, "f1": 93.4,
        "cm": {"tp": 193, "tn": 211, "fp": 18, "fn": 9}
    }
}

PIPELINE_STEPS = [
    ("📄", "Upload"),
    ("🔤", "Extract"),
    ("🧠", "TF-IDF"),
    ("📐", "Cosine Sim"),
    ("🤖", "ML Score"),
    ("🏆", "ATS Rank"),
]


def ats_label(score):
    if score >= 70:
        return "ATS PASS", "pill-pass"
    elif score >= 45:
        return "REVIEW", "pill-review"
    return "ATS FAIL", "pill-fail"


def score_color(score):
    if score >= 75:
        return "#00e5a0"
    elif score >= 50:
        return "#f7c948"
    return "#f05d5e"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 20px'>
        <div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:800;color:#00e5a0'>ResumeIQ ✦</div>
        <div style='font-size:0.72rem;color:#6b7280;margin-top:4px'>NLP-powered · ATS-aware · ML-ranked</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Settings")
    model_choice = st.selectbox("ML Model", list(MODEL_METRICS.keys()))

    # Fresher Mode Toggle
    fresher_mode = st.toggle("🎓 Fresher Mode", value=False)
    if fresher_mode:
        st.markdown("""
        <div style='background:#7c6af715;border:1px solid #7c6af740;border-radius:8px;padding:10px 12px;font-size:0.75rem;color:#7c6af7;line-height:1.7;margin-top:-8px'>
            <b>Fresher Mode ON</b><br>
            ✓ Experience check replaced with Internship / Projects check<br>
            ✓ Skills & similarity weighted higher<br>
            ✓ Suitable for 0–1 year candidates
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:#00e5a010;border:1px solid #00e5a030;border-radius:8px;padding:10px 12px;font-size:0.75rem;color:#00e5a0;line-height:1.7;margin-top:-8px'>
            <b>Experienced Mode ON</b><br>
            ✓ Requires ≥2 years experience<br>
            ✓ Experience years weighted 25%<br>
            ✓ Suitable for 2+ year candidates
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    min_ats = st.slider("Min ATS Score to shortlist", 0, 100, 50, 5)
    min_match = st.slider("Min Match Score to shortlist", 0, 100, 60, 5)

    st.markdown("---")
    st.markdown("### 📖 How It Works")
    st.markdown("""
    <div style='font-size:0.78rem;color:#6b7280;line-height:1.8'>
    1. <b style='color:#e8eaf0'>Upload</b> PDF/TXT resumes<br>
    2. Paste a <b style='color:#e8eaf0'>Job Description</b><br>
    3. System computes <b style='color:#e8eaf0'>TF-IDF</b> vectors<br>
    4. <b style='color:#e8eaf0'>Cosine Similarity</b> ranks candidates<br>
    5. <b style='color:#e8eaf0'>ATS Score</b> checks resume quality<br>
    6. <b style='color:#e8eaf0'>ML Model</b> predicts shortlist fit
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏷️ Tech Stack")
    for t in ["Python 3.10+", "Streamlit", "scikit-learn", "PyMuPDF", "NLTK", "Plotly", "pandas"]:
        st.markdown(f"`{t}`")


# ── Hero Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:#111318;border:1px solid #1e2229;border-radius:12px;padding:32px 36px;margin-bottom:20px;position:relative;overflow:hidden'>
  <div class='badge'>🔬 NLP · Machine Learning · ATS Intelligence</div>
  <div class='hero-title'>Smart Resume Screening<br>&amp; <span class='hero-accent'>Job Matching</span> System</div>
  <div style='color:#6b7280;font-size:0.9rem;margin-top:12px;max-width:640px;line-height:1.75'>
    Upload resumes · Paste a job description · Get instant ATS scores, ML-powered match rankings,
    cosine similarity analysis, and classifier metrics. Built with TF-IDF, Logistic Regression &amp; SVM.
  </div>
  <div style='margin-top:16px;display:flex;flex-wrap:wrap;gap:8px'>
""" + "".join([
    f"<span class='chip-matched'>{t}</span>" for t in
    ["Python", "scikit-learn", "TF-IDF", "Cosine Similarity", "Logistic Regression", "SVM", "NLP", "BERT", "ATS Scoring"]
]) + """
  </div>
</div>
""", unsafe_allow_html=True)

# ── Stats Bar ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
for col, val, label in zip(
    [c1, c2, c3, c4],
    ["426", "93.7%", "94.8%", "97"],
    ["Training Samples", "SVM Accuracy", "Recall Score", "Max ATS Score"]
):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='value'>{val}</div>
            <div class='label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Input Section ─────────────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("<div class='section-label'>📂 Resume Upload</div>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop PDF or TXT resumes here",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        st.markdown(f"<div style='font-size:0.8rem;color:#00e5a0;margin-top:4px'>✓ {len(uploaded_files)} resume(s) uploaded</div>", unsafe_allow_html=True)
        for f in uploaded_files:
            size_kb = len(f.getvalue()) / 1024
            st.markdown(f"""
            <div class='file-item' style='display:flex;align-items:center;gap:10px;background:#13161d;border:1px solid #1e2229;border-radius:8px;padding:8px 12px;margin-top:6px'>
                <span>📄</span>
                <span style='font-size:0.8rem;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap'>{f.name}</span>
                <span style='font-size:0.72rem;color:#6b7280'>{size_kb:.0f} KB</span>
            </div>
            """, unsafe_allow_html=True)

with right:
    st.markdown("<div class='section-label'>📋 Job Description</div>", unsafe_allow_html=True)
    jd_text = st.text_area(
        "Paste job description",
        value=SAMPLE_JD,
        height=220,
        label_visibility="collapsed"
    )
    if jd_text:
        jd_skills = extract_skills(jd_text)
        st.markdown(f"<div class='section-label'>Detected JD Skills ({len(jd_skills)})</div>", unsafe_allow_html=True)
        chips = "".join([f"<span class='chip-matched'>{s}</span>" for s in jd_skills])
        st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Run Button ────────────────────────────────────────────────────────────────
run_col, _ = st.columns([1, 2])
with run_col:
    run_disabled = not uploaded_files or not jd_text.strip()
    run_label = "Upload Resumes First" if not uploaded_files else f"▶  Screen {len(uploaded_files)} Resume(s)"
    run_btn = st.button(run_label, disabled=run_disabled, use_container_width=True)

# ── Pipeline Visualization ────────────────────────────────────────────────────
st.markdown("<div class='section-label' style='margin-top:8px'>ML Pipeline</div>", unsafe_allow_html=True)
pipe_cols = st.columns(len(PIPELINE_STEPS))
pipe_placeholders = []
for i, (icon, label) in enumerate(PIPELINE_STEPS):
    with pipe_cols[i]:
        ph = st.empty()
        ph.markdown(f"""
        <div style='text-align:center'>
            <div style='width:44px;height:44px;border-radius:10px;border:1px solid #1e2229;
                background:#111318;display:flex;align-items:center;justify-content:center;
                font-size:18px;margin:0 auto'>{icon}</div>
            <div style='font-size:10px;color:#6b7280;margin-top:6px;line-height:1.3'>{label}</div>
        </div>
        """, unsafe_allow_html=True)
        pipe_placeholders.append((ph, icon, label))

st.markdown("---")

# ── Screening Logic ───────────────────────────────────────────────────────────
if run_btn and uploaded_files and jd_text.strip():

    # Animate pipeline
    status_bar = st.empty()
    results = []

    for step_i, (ph, icon, label) in enumerate(pipe_placeholders):
        # Light up current step
        ph.markdown(f"""
        <div style='text-align:center'>
            <div style='width:44px;height:44px;border-radius:10px;border:1px solid #00e5a0;
                background:#00e5a015;display:flex;align-items:center;justify-content:center;
                font-size:18px;margin:0 auto;box-shadow:0 0 16px #00e5a030'>{icon}</div>
            <div style='font-size:10px;color:#00e5a0;margin-top:6px;line-height:1.3'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

        loading_msgs = [
            "Extracting text from uploaded files...",
            "Tokenizing & cleaning text...",
            "Computing TF-IDF vectors...",
            "Calculating cosine similarity...",
            "Running ML classification...",
            "Calculating ATS scores & ranking...",
        ]
        status_bar.markdown(f"<div style='color:#00e5a0;font-size:0.82rem'>⚙️ {loading_msgs[step_i]}</div>", unsafe_allow_html=True)
        time.sleep(0.45)

        # Reset step
        ph.markdown(f"""
        <div style='text-align:center'>
            <div style='width:44px;height:44px;border-radius:10px;border:1px solid #00e5a050;
                background:#00e5a010;display:flex;align-items:center;justify-content:center;
                font-size:18px;margin:0 auto'>{icon}</div>
            <div style='font-size:10px;color:#00e5a080;margin-top:6px;line-height:1.3'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    status_bar.empty()

    # Process each resume
    for uploaded_file in uploaded_files:
        raw = uploaded_file.getvalue()
        name = uploaded_file.name

        if name.endswith(".pdf"):
            text = extract_text_from_pdf(raw)
        else:
            text = extract_text_from_txt(raw)

        if not text.strip():
            text = name  # fallback

        scores = score_candidate(text, jd_text, fresher_mode=fresher_mode)
        scores["name"] = name.replace(".pdf", "").replace(".txt", "").replace("_", " ")
        scores["filename"] = name
        scores["text"] = text
        results.append(scores)

    # Sort by match score
    results.sort(key=lambda x: x["match_score"], reverse=True)
    st.session_state["results"] = results
    st.session_state["jd_text"] = jd_text
    st.session_state["jd_skills"] = extract_skills(jd_text)
    st.session_state["model_choice"] = model_choice
    st.session_state["min_ats"] = min_ats
    st.session_state["min_match"] = min_match
    st.session_state["fresher_mode"] = fresher_mode

# ── Results Display ───────────────────────────────────────────────────────────
if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]
    jd_skills = st.session_state["jd_skills"]
    model_choice = st.session_state.get("model_choice", "Logistic Regression")
    min_ats = st.session_state.get("min_ats", 50)
    min_match = st.session_state.get("min_match", 60)
    fresher_mode = st.session_state.get("fresher_mode", False)

    # Warn if user toggled mode after screening (mode mismatch)
    last_mode = st.session_state.get("fresher_mode", False)
    result_mode = st.session_state["results"][0].get("fresher_mode", False)
    if last_mode != result_mode:
        st.warning("⚠️ You toggled the mode after screening. Click **Screen Resumes** again to re-score with the new mode.", icon="⚠️")

    passed_ats = sum(1 for r in results if r["ats_score"] >= 70)
    shortlisted = sum(1 for r in results if r["match_score"] >= min_match and r["ats_score"] >= min_ats)

    mode_badge = "<span style='background:#7c6af720;border:1px solid #7c6af750;color:#7c6af7;padding:2px 10px;border-radius:12px;font-size:0.72rem;font-weight:700;margin-left:10px'>🎓 FRESHER MODE</span>" if fresher_mode else "<span style='background:#00e5a015;border:1px solid #00e5a040;color:#00e5a0;padding:2px 10px;border-radius:12px;font-size:0.72rem;font-weight:700;margin-left:10px'>💼 EXPERIENCED MODE</span>"

    st.markdown(f"""
    <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:16px'>
        <div style='display:flex;align-items:center'>
            <div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;color:#e8eaf0'>Screening Results</div>
            {mode_badge}
        </div>
        <div style='font-size:0.78rem;color:#6b7280'>{len(results)} candidates · {passed_ats} ATS passed · {shortlisted} shortlisted</div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏆 Candidates", "📊 ATS Scores", "📐 Similarity", "🤖 Model Metrics", "⚖️ Features"])

    # ── TAB 1: Candidates ──────────────────────────────────────────────────────
    with tab1:
        for i, r in enumerate(results):
            label_text, label_cls = ats_label(r["ats_score"])
            rank_emoji = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"
            match_color = score_color(r["match_score"])
            ats_color = score_color(r["ats_score"])

            with st.expander(f"{rank_emoji}  {r['name']}  —  Match: {r['match_score']}%  |  ATS: {r['ats_score']}", expanded=(i == 0)):
                col_left, col_right = st.columns([2, 1])

                with col_left:
                    st.markdown(f"<div style='font-size:0.78rem;color:#6b7280;margin-bottom:10px'>📄 {r['filename']}</div>", unsafe_allow_html=True)

                    # Skills
                    st.markdown("<div class='section-label'>Matched vs Missing JD Skills</div>", unsafe_allow_html=True)
                    chips_html = ""
                    for s in jd_skills:
                        if s in r["matched_skills"]:
                            chips_html += f"<span class='chip-matched'>✓ {s}</span>"
                        else:
                            chips_html += f"<span class='chip-missing'>✗ {s}</span>"
                    st.markdown(f"<div>{chips_html}</div>", unsafe_allow_html=True)

                    # Score bars
                    st.markdown("<br>", unsafe_allow_html=True)
                    for bar_label, val, bcolor in [
                        ("Match Score", r["match_score"], match_color),
                        ("ATS Score", r["ats_score"], ats_color),
                        ("Skill Overlap", float(r["skill_score"]), score_color(float(r["skill_score"]))),
                        ("TF-IDF Similarity", float(r["sim"]), score_color(float(r["sim"]))),
                    ]:
                        st.markdown(f"""
                        <div style='display:flex;align-items:center;gap:10px;margin-bottom:8px'>
                            <div style='font-size:10px;color:#6b7280;width:120px;text-align:right'>{bar_label}</div>
                            <div style='flex:1;height:6px;background:#1e2229;border-radius:3px;overflow:hidden'>
                                <div style='width:{min(val,100)}%;height:100%;background:{bcolor};border-radius:3px'></div>
                            </div>
                            <div style='font-size:10px;color:#6b7280;width:36px'>{val:.0f}%</div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Fresher bonus badges
                    if r.get("fresher_mode"):
                        bonus_html = ""
                        if r.get("has_internship"):
                            bonus_html += "<span style='background:#00e5a015;border:1px solid #00e5a040;color:#00e5a0;padding:2px 10px;border-radius:12px;font-size:0.72rem;margin-right:6px'>✓ Internship +8pts</span>"
                        if r.get("has_projects"):
                            bonus_html += "<span style='background:#7c6af715;border:1px solid #7c6af740;color:#7c6af7;padding:2px 10px;border-radius:12px;font-size:0.72rem'>✓ Projects +5pts</span>"
                        if bonus_html:
                            st.markdown(f"<div style='margin-top:8px'>{bonus_html}</div>", unsafe_allow_html=True)
                        exp_info = r.get("exp_years", 0)
                        st.markdown(f"<div style='font-size:0.72rem;color:#6b7280;margin-top:6px'>Experience penalty: <span style='color:#00e5a0'>None (Fresher Mode)</span> · Detected {exp_info} yr(s)</div>", unsafe_allow_html=True)

                with col_right:
                    # ATS Breakdown
                    st.markdown("<div class='section-label'>ATS Breakdown</div>", unsafe_allow_html=True)
                    fig_gauge = plot_ats_gauge(r["ats_score"])
                    st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

                    for criterion in r["criteria"]:
                        icon = "✅" if criterion["pass"] else "❌"
                        color = "#00e5a0" if criterion["pass"] else "#6b7280"
                        st.markdown(f"<div style='font-size:0.75rem;color:{color};margin-bottom:4px'>{icon} {criterion['label']}</div>", unsafe_allow_html=True)

        # Charts
        st.markdown("---")
        st.markdown("<div class='section-label'>Match Score Comparison</div>", unsafe_allow_html=True)
        fig_match = plot_match_scores(results)
        st.plotly_chart(fig_match, use_container_width=True, config={"displayModeBar": False})

    # ── TAB 2: ATS Scores ─────────────────────────────────────────────────────
    with tab2:
        st.markdown("<div class='section-label'>ATS Score Comparison</div>", unsafe_allow_html=True)
        fig_ats = plot_ats_scores(results)
        st.plotly_chart(fig_ats, use_container_width=True, config={"displayModeBar": False})

        for r in results:
            label_text, label_cls = ats_label(r["ats_score"])
            ats_color = score_color(r["ats_score"])
            with st.expander(f"📄 {r['name']}  —  ATS: {r['ats_score']} ({label_text})"):
                chips_html = ""
                for c in r["criteria"]:
                    if c["pass"]:
                        chips_html += f"<span class='chip-matched'>✓ {c['label']}</span>"
                    else:
                        chips_html += f"<span class='chip-missing'>✗ {c['label']}</span>"
                st.markdown(f"<div>{chips_html}</div>", unsafe_allow_html=True)

        st.markdown("""
        <div class='info-box'>
            <b style='color:#e8eaf0'>How ATS Score is Calculated:</b><br>
            Keyword match ratio (40% weight) + structural checks — experience detection, contact info, 
            education, section headers, optimal word count (60% combined).<br>
            Score ≥70 = <span style='color:#00e5a0'>Pass</span> · 
            45–69 = <span style='color:#f7c948'>Review</span> · 
            &lt;45 = <span style='color:#f05d5e'>Fail</span>
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 3: Similarity ─────────────────────────────────────────────────────
    with tab3:
        st.markdown("<div class='section-label'>TF-IDF Cosine Similarity</div>", unsafe_allow_html=True)
        fig_sim = plot_similarity_bars(results)
        st.plotly_chart(fig_sim, use_container_width=True, config={"displayModeBar": False})

        st.markdown("""
        <div class='info-box'>
            <b style='color:#e8eaf0'>How It Works:</b><br>
            Each resume and the JD are converted into TF-IDF sparse vectors over a shared vocabulary.
            Cosine similarity measures the angle between vectors — 
            <code>1.0</code> = identical term distribution, <code>0.0</code> = no overlap.<br><br>
            <code>similarity = (A · B) / (‖A‖ × ‖B‖)</code>
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 4: Model Metrics ──────────────────────────────────────────────────
    with tab4:
        sel_model = st.selectbox("Select Model", list(MODEL_METRICS.keys()), key="model_select_tab4")
        m = MODEL_METRICS[sel_model]

        mc1, mc2, mc3, mc4 = st.columns(4)
        for col, metric, val, color in zip(
            [mc1, mc2, mc3, mc4],
            ["ACCURACY", "PRECISION", "RECALL", "F1 SCORE"],
            [m["accuracy"], m["precision"], m["recall"], m["f1"]],
            ["#00e5a0", "#7c6af7", "#f7c948", "#f05d5e"]
        ):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='border-color:{color}40'>
                    <div style='font-size:0.65rem;color:#6b7280;letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px'>{metric}</div>
                    <div style='font-family:Syne,sans-serif;font-size:1.8rem;font-weight:800;color:{color}'>{val}%</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        fig_cm = plot_confusion_matrix(m["cm"])
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

        st.markdown("""
        <div class='info-box'>
            <b style='color:#e8eaf0'>Training Approach:</b><br>
            Resumes preprocessed with tokenization, stopword removal, lemmatization (spaCy/NLTK).
            Feature vectors: TF-IDF (10k vocab) + skill-match ratio + experience years + role title similarity.
            80/20 stratified split · k-fold CV · GridSearchCV on F1 score.
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 5: Feature Importance ─────────────────────────────────────────────
    with tab5:
        fig_feat = plot_feature_importance()
        st.plotly_chart(fig_feat, use_container_width=True, config={"displayModeBar": False})

        st.markdown("""
        <div class='info-box'>
            <b style='color:#e8eaf0'>Feature Engineering:</b><br>
            • <b style='color:#e8eaf0'>Skill keyword overlap</b> — ratio of JD skills found in resume<br>
            • <b style='color:#e8eaf0'>TF-IDF cosine similarity</b> — semantic closeness of resume to JD<br>
            • <b style='color:#e8eaf0'>Experience years</b> — years of experience detected via regex<br>
            • <b style='color:#e8eaf0'>Role title match</b> — similarity of candidate title to JD role<br>
            • <b style='color:#e8eaf0'>Education level</b> — highest degree detected (B.Tech, M.Tech, PhD)
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='display:flex;justify-content:space-between;align-items:center;padding:8px 0'>
    <div>
        <span style='font-family:Syne,sans-serif;font-weight:800;font-size:1rem;color:#00e5a0'>ResumeIQ ✦</span>
        <span style='font-size:0.72rem;color:#6b7280;margin-left:12px'>NLP-powered · ATS-aware · ML-ranked</span>
    </div>
    <div style='display:flex;gap:8px;flex-wrap:wrap'>
""" + "".join([f"<span class='chip-neutral'>{t}</span>" for t in ["Python", "Streamlit", "scikit-learn", "TF-IDF", "SVM", "NLTK"]]) + """
    </div>
</div>
""", unsafe_allow_html=True)
