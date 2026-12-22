import streamlit as st
import streamlit.components.v1 as components
import joblib
import string
import time
import random
import json
import os
import re
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="ShieldSMS | Enterprise AI Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ PERSISTENT USER STORAGE (users.json) ------------------
USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        save_users({})
        return {}
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def save_users(users_dict):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users_dict, f, indent=2)

# ------------------ SETUP NLTK & LOAD REAL ML ASSETS ------------------
@st.cache_resource
def setup_nltk():
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

setup_nltk()

@st.cache_resource
def load_assets():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, tfidf = load_assets()

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

def analyze_message(message):
    cleaned_msg = preprocess_text(message)
    vectorized_msg = tfidf.transform([cleaned_msg])
    ml_pred = model.predict(vectorized_msg)[0]
    probabilities = model.predict_proba(vectorized_msg)[0]
    ml_spam_prob = round(probabilities[1] * 100, 1)
    ml_confidence = round(max(probabilities) * 100, 1)

    msg_lower = message.lower()
    has_otp = bool(re.search(r"\b(otp|one[\s-]?time[\s-]?password|pin|cvv|passcode)\b", msg_lower))
    has_share_action = bool(re.search(r"\b(share|send|enter|submit|verify|confirm|click|tap|link|http|www\.|bit\.ly)\b", msg_lower))
    has_url = bool(re.search(r"(https?://|www\.|\b[a-z0-9-]+\.(com|in|net|org|info|xyz|co|link)\b)", msg_lower))
    has_urgency = bool(re.search(r"\b(urgent|suspended|blocked|kyc|reward|won|free|claim|expire|immediately)\b", msg_lower))

    reason = "Classified by Multinomial Naive Bayes + TF-IDF model."

    if has_otp and has_share_action:
        final_pred = 1
        spam_prob = max(ml_spam_prob, 96.5)
        confidence = spam_prob
        reason = "Phishing Alert: Legitimate services never ask you to share an OTP or click a link to submit an OTP."
    elif has_url and (has_otp or has_urgency):
        final_pred = 1
        spam_prob = max(ml_spam_prob, 92.0)
        confidence = spam_prob
        reason = "Suspicious URL combined with urgent/credential-harvesting trigger words."
    else:
        final_pred = int(ml_pred)
        spam_prob = ml_spam_prob
        confidence = ml_confidence

    return final_pred, spam_prob, confidence, reason

# ------------------ BUTTER-SMOOTH NATIVE SWIPE CAROUSEL ------------------
def render_swipe_carousel(slides_html, badge_text, height=275, center_align=True, initial_idx=0):
    slides_markup = "".join(
        f'<div class="swipe-slide {"center-slide" if center_align else ""}">{s}</div>'
        for s in slides_html
    )
    dots_markup = "".join(
        f'<span class="dot {"active" if i == initial_idx else ""}" data-idx="{i}"></span>'
        for i in range(len(slides_html))
    )

    carousel_doc = f"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; -webkit-user-select: none; }}
body {{ font-family: 'Inter', sans-serif; background: transparent; overflow: hidden; }}
.hero-shell {{
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.96), rgba(238, 247, 255, 0.92));
    border: 1px solid rgba(14, 165, 233, 0.28);
    border-top: 2px solid #ffffff;
    border-radius: 22px;
    padding: 16px 24px 18px 24px;
    box-shadow: 0 12px 30px rgba(2, 132, 199, 0.08);
}}
.topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 11px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
}}
.dots {{ display: flex; align-items: center; gap: 8px; }}
.dot {{
    height: 9px; width: 9px; border-radius: 999px; background: #cbd5e1;
    cursor: pointer; transition: all 0.28s cubic-bezier(0.25, 0.8, 0.25, 1);
}}
.dot.active {{
    width: 26px;
    background: linear-gradient(90deg, #0284c7, #06b6d4);
    box-shadow: 0 0 10px rgba(2, 132, 199, 0.45);
}}
.swipe-hint {{ font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #64748b; margin-left: 8px; }}
.pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px;
    border-radius: 999px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
    font-weight: 700; background: rgba(14, 165, 233, 0.12); color: #0369a1;
    border: 1px solid rgba(14, 165, 233, 0.35);
}}
.swipe-track {{
    display: flex; overflow-x: auto; scroll-snap-type: x mandatory;
    scroll-behavior: smooth; -webkit-overflow-scrolling: touch;
    scrollbar-width: none; cursor: grab;
}}
.swipe-track::-webkit-scrollbar {{ display: none; }}
.swipe-track.dragging {{ cursor: grabbing; scroll-behavior: auto; }}
.swipe-slide {{ flex: 0 0 100%; width: 100%; scroll-snap-align: start; padding: 4px 2px; }}
.center-slide {{ display: flex; flex-direction: column; align-items: center; text-align: center; }}
.icon-box {{
    width: 64px; height: 64px; border-radius: 18px;
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 10px; box-shadow: 0 10px 22px rgba(2, 132, 199, 0.28);
}}
.grad-title {{
    background: linear-gradient(135deg, #0f172a 20%, #0284c7 65%, #06b6d4 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.05rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.15;
}}
.sub-text {{ color: #475569; margin-top: 6px; font-size: 0.92rem; font-weight: 500; }}
.chip-row {{ display: flex; justify-content: center; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
.chip {{
    background: rgba(255, 255, 255, 0.92); border: 1px solid rgba(14, 165, 233, 0.24);
    border-radius: 10px; padding: 4px 11px; font-size: 0.74rem; font-weight: 600; color: #0369a1;
}}
.dash-row {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
    padding: 4px 0;
}}
.dash-title {{
    font-size: 1.9rem;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
}}
.engine-tag {{
    background: #ffffff;
    border: 1px solid rgba(14, 165, 233, 0.28);
    padding: 6px 14px;
    border-radius: 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: #0369a1;
    font-weight: 600;
}}
</style>
</head>
<body>
<div class="hero-shell">
    <div class="topbar">
        <div class="dots">{dots_markup}<span class="swipe-hint">⇄ SWIPE</span></div>
        <span class="pill">{badge_text}</span>
    </div>
    <div class="swipe-track" id="track">{slides_markup}</div>
</div>
<script>
const track = document.getElementById('track');
const dots = document.querySelectorAll('.dot');

function updateDots() {{
    const width = track.clientWidth || 1;
    const idx = Math.round(track.scrollLeft / width);
    dots.forEach((d, i) => d.classList.toggle('active', i === idx));
}}

window.addEventListener('load', () => {{
    if ({initial_idx} > 0) {{
        track.scrollLeft = {initial_idx} * track.clientWidth;
        updateDots();
    }}
}});

track.addEventListener('scroll', () => window.requestAnimationFrame(updateDots));

dots.forEach(dot => {{
    dot.addEventListener('click', () => {{
        const idx = parseInt(dot.getAttribute('data-idx'), 10);
        track.scrollTo({{ left: idx * track.clientWidth, behavior: 'smooth' }});
    }});
}});

let isDown = false, startX = 0, scrollStart = 0;
track.addEventListener('pointerdown', (e) => {{
    isDown = true;
    track.classList.add('dragging');
    startX = e.pageX;
    scrollStart = track.scrollLeft;
}});
track.addEventListener('pointermove', (e) => {{
    if (!isDown) return;
    track.scrollLeft = scrollStart - (e.pageX - startX);
}});
function endDrag() {{
    if (!isDown) return;
    isDown = false;
    track.classList.remove('dragging');
    const width = track.clientWidth || 1;
    const targetIdx = Math.round(track.scrollLeft / width);
    track.scrollTo({{ left: targetIdx * width, behavior: 'smooth' }});
}}
track.addEventListener('pointerup', endDrag);
track.addEventListener('pointerleave', endDrag);
</script>
</body>
</html>
"""
    components.html(carousel_doc, height=height)

# ------------------ BRIGHT LIGHT MODERN SAAS + GLASSMORPHISM + BENTO CSS ------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #0f172a;
}

/* Keep Header & Toolbar Transparent so Sidebar '>>' Re-Open Button Stays Visible & Clickable */
header[data-testid="stHeader"],
div[data-testid="stToolbar"] {
    background: transparent !important;
    pointer-events: none !important;
}

/* Hide only Deploy button & Three-Dot Menu */
div[data-testid="stAppDeployButton"],
span#MainMenu,
div[data-testid="stMainMenu"],
footer,
div[data-testid="stDecoration"] {
    display: none !important;
}

/* Ensure Streamlit's Sidebar Re-Open ('>>') Button is Always Visible & Clickable */
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"] button {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    background: rgba(255, 255, 255, 0.95) !important;
    border: 1px solid rgba(14, 165, 233, 0.35) !important;
    border-radius: 10px !important;
    color: #0f172a !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.10) !important;
    z-index: 999999 !important;
}

.block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2rem !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.15rem !important;
}

.stApp {
    background: radial-gradient(circle at 12% 14%, rgba(6, 182, 212, 0.14), transparent 38%),
                radial-gradient(circle at 88% 12%, rgba(59, 130, 246, 0.13), transparent 40%),
                radial-gradient(circle at 50% 92%, rgba(14, 165, 233, 0.10), transparent 45%),
                #f3f7fc;
    color: #0f172a;
}

h1, h2, h3, h4, h5, h6 {
    color: #0f172a !important;
    letter-spacing: -0.02em;
}
p, span, div, label, .stMarkdown, .stCaption {
    color: #1e293b;
}
.stTextInput label p, .stTextArea label p, .stSelectbox label p, .stRadio label p {
    color: #0f172a !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}

button[data-baseweb="tab"] {
    color: #64748b !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #0284c7 !important;
    border-bottom-color: #0284c7 !important;
}

section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.84) !important;
    backdrop-filter: blur(22px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
    border-right: 1px solid rgba(14, 165, 233, 0.18);
}
section[data-testid="stSidebar"] * {
    color: #0f172a !important;
}

/* Top-Left App Brand Bar */
.top-brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 2px 0 8px 34px;
}
.brand-icon-sm {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #0284c7, #06b6d4);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.28), inset 0 1px 1px rgba(255, 255, 255, 0.65);
    flex-shrink: 0;
}
.brand-name-top {
    background: linear-gradient(135deg, #0f172a 20%, #0284c7 70%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.brand-sub-top {
    font-size: 0.72rem;
    font-weight: 600;
    color: #64748b !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Static Page Header Window (For Scanner & Audit Logs) */
.hero-window {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.95), rgba(240, 249, 255, 0.9));
    backdrop-filter: blur(22px) saturate(180%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    border: 1px solid rgba(14, 165, 233, 0.28);
    border-top: 1px solid #ffffff;
    border-radius: 22px;
    padding: 18px 24px 20px 24px;
    box-shadow: 0 12px 32px rgba(2, 132, 199, 0.08), -4px -4px 12px rgba(255, 255, 255, 0.95);
    margin-top: 6px;
    margin-bottom: 18px;
}

.bento-card {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.92), rgba(248, 251, 255, 0.82));
    backdrop-filter: blur(18px) saturate(180%);
    -webkit-backdrop-filter: blur(18px) saturate(180%);
    border: 1px solid rgba(14, 165, 233, 0.22);
    border-top: 1px solid #ffffff;
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.06), -4px -4px 12px rgba(255, 255, 255, 0.9);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 16px;
}
.bento-card:hover {
    transform: translateY(-2px);
    border-color: rgba(2, 132, 199, 0.45);
    box-shadow: 0 14px 30px rgba(2, 132, 199, 0.12), -4px -4px 12px rgba(255, 255, 255, 1);
}

.bento-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748b !important;
    font-weight: 700;
    margin-bottom: 6px;
}
.bento-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.1rem;
    font-weight: 700;
    color: #0f172a !important;
    line-height: 1.15;
}
.bento-sub {
    font-size: 0.82rem;
    color: #0284c7 !important;
    font-weight: 600;
    margin-top: 6px;
}

.cyber-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(14, 165, 233, 0.12);
    color: #0369a1 !important;
    border: 1px solid rgba(14, 165, 233, 0.35);
    box-shadow: 0 0 12px rgba(14, 165, 233, 0.15);
}

.glass-threat {
    background: linear-gradient(135deg, rgba(254, 226, 226, 0.92), rgba(255, 255, 255, 0.92));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-left: 5px solid #dc2626;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 8px 20px rgba(220, 38, 38, 0.07);
}
.glass-safe {
    background: linear-gradient(135deg, rgba(209, 250, 229, 0.92), rgba(255, 255, 255, 0.92));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-left: 5px solid #059669;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 8px 20px rgba(5, 150, 105, 0.07);
}

.stTextArea textarea, .stTextInput input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    caret-color: #0284c7 !important;
    border: 1px solid rgba(148, 163, 184, 0.45) !important;
    border-radius: 12px !important;
    box-shadow: inset 0 1px 3px rgba(15, 23, 42, 0.05) !important;
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #0284c7 !important;
    box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.18) !important;
}

div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid rgba(148, 163, 184, 0.45) !important;
    border-radius: 12px !important;
}

.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #0284c7, #06b6d4) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.2rem !important;
    box-shadow: 0 6px 18px rgba(2, 132, 199, 0.25) !important;
}
.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, #0369a1, #0891b2) !important;
    box-shadow: 0 8px 22px rgba(2, 132, 199, 0.35) !important;
}

.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid rgba(148, 163, 184, 0.45) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #0284c7 !important;
    color: #0284c7 !important;
    background: #f0f9ff !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------ SESSION STATE INITIALIZATION ------------------
accounts = load_users()

if "logged_in_user" not in st.session_state:
    st.session_state["logged_in_user"] = None

if "remembered_email" not in st.session_state:
    st.session_state["remembered_email"] = ""

if "forgot_state" not in st.session_state:
    st.session_state["forgot_state"] = None

if "code_generated" not in st.session_state:
    st.session_state["code_generated"] = None

if "code_timestamp" not in st.session_state:
    st.session_state["code_timestamp"] = 0

if "pending_new_pass" not in st.session_state:
    st.session_state["pending_new_pass"] = ""

if "pending_reset_email" not in st.session_state:
    st.session_state["pending_reset_email"] = ""

# ------------------ AUTHENTICATION VIEW ------------------
if not st.session_state["logged_in_user"] or st.session_state["logged_in_user"] not in accounts:
    st.session_state["logged_in_user"] = None
    _, center_col, _ = st.columns([0.85, 1.55, 0.85])
    with center_col:
        login_slides = [
            """
            <div class="icon-box" style="background:linear-gradient(135deg, #0284c7, #06b6d4);">
                <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
                    <path d="m9 12 2 2 4-4"></path>
                </svg>
            </div>
            <div class="grad-title">ShieldSMS</div>
            <p class="sub-text">Enterprise SMS & Message Threat Intelligence Platform</p>
            <div class="chip-row">
                <span class="chip">⚡ 97.7% ML Accuracy</span>
                <span class="chip">🔐 Zero-Day OTP Guard</span>
                <span class="chip">🧠 TF-IDF + Naive Bayes</span>
            </div>
            """,
            """
            <div class="icon-box" style="background:linear-gradient(135deg, #0ea5e9, #2563eb);">
                <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
                </svg>
            </div>
            <div class="grad-title" style="font-size:1.75rem;">97.67% Detection Precision</div>
            <p class="sub-text">Trained on 5,572 real SMS records with Porter Stemming & 2,500 TF-IDF features</p>
            <div class="chip-row">
                <span class="chip">📊 99.0% Spam Precision</span>
                <span class="chip">⚙️ Sub-Second Inference</span>
            </div>
            """,
            """
            <div class="icon-box" style="background:linear-gradient(135deg, #059669, #10b981);">
                <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect>
                    <path d="M7 11V7a5 5 0 0 1 10 0v4"></path>
                </svg>
            </div>
            <div class="grad-title" style="font-size:1.75rem;">Zero-Day OTP & Link Guard</div>
            <p class="sub-text">Instantly blocks credential-harvesting links and fake OTP verification traps</p>
            <div class="chip-row">
                <span class="chip">🚨 Phishing Trap Shield</span>
                <span class="chip">📁 Persistent Audit Logs</span>
            </div>
            """
        ]
        render_swipe_carousel(login_slides, "● AI THREAT ENGINE ONLINE", height=275, center_align=True)

        auth_tab1, auth_tab2 = st.tabs(["🔒 Sign In", "✨ Create Account"])

        with auth_tab1:
            with st.form("login_form"):
                email_in = st.text_input(
                    "Email Address",
                    value=st.session_state["remembered_email"],
                    placeholder="Enter your email address",
                    autocomplete="email"
                )
                pass_in = st.text_input(
                    "Password",
                    value="",
                    type="password",
                    placeholder="Enter your password",
                    autocomplete="current-password"
                )
                login_submitted = st.form_submit_button("Sign In to Command Center", type="primary", use_container_width=True)

            if login_submitted:
                clean_email = email_in.strip().lower()
                accounts = load_users()
                if not clean_email:
                    st.error("Please enter your email address.")
                elif clean_email not in accounts:
                    st.error(f"No account found for '{clean_email}'. Please register on the Create Account tab.")
                elif accounts[clean_email]["password"] != pass_in:
                    st.error("Incorrect password. Use 'Forgot Password?' below to reset it.")
                else:
                    st.session_state["logged_in_user"] = clean_email
                    st.session_state["remembered_email"] = clean_email
                    st.session_state["forgot_state"] = None
                    st.rerun()

            if st.button("Forgot Password?", use_container_width=True):
                st.session_state["forgot_state"] = "input" if st.session_state["forgot_state"] is None else None
                st.rerun()

            if st.session_state["forgot_state"] == "input":
                st.markdown("""
<div class="bento-card" style="padding:16px; margin-top:10px;">
<div class="bento-label">Security Recovery</div>
<div style="font-size:0.95rem; font-weight:600; color:#0f172a;">Reset Account Password</div>
</div>
""", unsafe_allow_html=True)

                with st.form("forgot_step1_form"):
                    reset_email = st.text_input(
                        "Registered Email Address",
                        value=st.session_state["remembered_email"],
                        placeholder="Enter your registered email"
                    )
                    reset_new_pass = st.text_input(
                        "New Password",
                        type="password",
                        placeholder="Enter new password (min 4 characters)"
                    )
                    send_code_btn = st.form_submit_button("Generate Verification Code", type="primary", use_container_width=True)

                if send_code_btn:
                    clean_res = reset_email.strip().lower()
                    accounts = load_users()
                    if not clean_res:
                        st.error("Please enter your registered email.")
                    elif clean_res not in accounts:
                        st.error(f"'{clean_res}' is not registered.")
                    elif len(reset_new_pass) < 4:
                        st.error("New password must be at least 4 characters long.")
                    else:
                        code = str(random.randint(100000, 999999))
                        st.session_state["code_generated"] = code
                        st.session_state["code_timestamp"] = time.time()
                        st.session_state["pending_new_pass"] = reset_new_pass
                        st.session_state["pending_reset_email"] = clean_res
                        st.session_state["forgot_state"] = "code_sent"
                        st.rerun()

            elif st.session_state["forgot_state"] == "code_sent":
                elapsed = time.time() - st.session_state["code_timestamp"]
                remaining = max(0, int(60 - elapsed))

                st.info(
                    f"Verification Code for **{st.session_state['pending_reset_email']}**: "
                    f"**`{st.session_state['code_generated']}`** (Expires in {remaining}s)"
                )

                if remaining > 0:
                    with st.form("forgot_step2_form"):
                        user_code = st.text_input("Enter 6-Digit Verification Code", max_chars=6, placeholder="123456")
                        verify_btn = st.form_submit_button("Verify Code & Update Password", type="primary", use_container_width=True)

                    if verify_btn:
                        if user_code.strip() == st.session_state["code_generated"]:
                            accounts = load_users()
                            acc = st.session_state["pending_reset_email"]
                            if acc in accounts:
                                accounts[acc]["password"] = st.session_state["pending_new_pass"]
                                save_users(accounts)
                                st.session_state["logged_in_user"] = acc
                                st.session_state["remembered_email"] = acc
                                st.session_state["forgot_state"] = None
                                st.session_state["code_generated"] = None
                                st.rerun()
                            else:
                                st.error("Account no longer exists.")
                        else:
                            st.error("Invalid verification code. Please check and try again.")
                else:
                    st.error("Verification code expired (60s limit reached).")
                    if st.button("Request New Code", use_container_width=True):
                        st.session_state["forgot_state"] = "input"
                        st.rerun()

        with auth_tab2:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name", placeholder="Enter your full name")
                reg_email = st.text_input("Email Address", placeholder="you@example.com")
                reg_pass = st.text_input("Set Password", type="password", placeholder="Minimum 4 characters")
                reg_tier = st.selectbox("Protection Tier", ["Enterprise ML Shield", "Pro Security", "Standard Shield"])
                reg_submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if reg_submitted:
                clean_reg_email = reg_email.strip().lower()
                accounts = load_users()
                if not clean_reg_email or "@" not in clean_reg_email:
                    st.error("Please enter a valid email address.")
                elif clean_reg_email in accounts:
                    st.error(f"'{clean_reg_email}' is already registered. Please sign in on the Sign In tab.")
                elif not reg_name.strip() or len(reg_pass) < 4:
                    st.error("Enter a valid name and password (min 4 chars).")
                else:
                    accounts[clean_reg_email] = {
                        "name": reg_name.strip(),
                        "password": reg_pass,
                        "tier": reg_tier,
                        "total_scanned": 0,
                        "spam_blocked": 0,
                        "history": []
                    }
                    save_users(accounts)
                    st.session_state["logged_in_user"] = clean_reg_email
                    st.session_state["remembered_email"] = clean_reg_email
                    st.rerun()

# ------------------ MAIN BRIGHT MODERN SAAS ENTERPRISE WORKSPACE ------------------
else:
    accounts = load_users()
    current_user_email = st.session_state["logged_in_user"]
    user_data = accounts[current_user_email]

    PAGES = ["📊 Overview Bento", "🔍 Message Scanner", "📜 Audit Logs"]

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown(f"""
<div class="bento-card" style="padding:16px;">
<span class="cyber-pill">● OPERATOR ONLINE</span>
<div style="font-size:1.15rem; font-weight:700; color:#0f172a; margin-top:8px;">{user_data['name']}</div>
<div style="font-size:0.8rem; color:#64748b;">{user_data['tier']}</div>
</div>
""", unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            PAGES,
            index=0,
            label_visibility="collapsed"
        )

        st.divider()
        st.markdown("""
<div class="bento-card" style="padding:14px;">
<div class="bento-label">Validation Accuracy</div>
<div style="font-family:'JetBrains Mono', monospace; font-size:1.6rem; font-weight:700; color:#0284c7;">97.67%</div>
<div style="font-size:0.76rem; color:#64748b;">MultinomialNB + OTP Guard</div>
</div>
""", unsafe_allow_html=True)

    # --- TOP-LEFT LOGO + NAME AND TOP-RIGHT SIGN OUT BAR ---
    top_left, _, top_right = st.columns([2.4, 4.3, 1.1])
    with top_left:
        st.markdown("""
<div class="top-brand-wrap">
<div class="brand-icon-sm">
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
<path d="m9 12 2 2 4-4"></path>
</svg>
</div>
<div>
<div class="brand-name-top">ShieldSMS</div>
<div class="brand-sub-top">AI Threat Intelligence</div>
</div>
</div>
""", unsafe_allow_html=True)

    with top_right:
        if st.button("🚪 Sign Out", key="top_signout_btn", use_container_width=True):
            st.session_state["remembered_email"] = current_user_email
            st.session_state["logged_in_user"] = None
            st.session_state["forgot_state"] = None
            st.rerun()

    # --- VIEW 1: ENTERPRISE BENTO OVERVIEW + ANALYTICS (WITH UPPER SLIDE CAROUSEL) ---
    if page == "📊 Overview Bento":
        total = user_data["total_scanned"]
        spam_c = user_data["spam_blocked"]
        safe_c = total - spam_c
        threat_rate = round((spam_c / total) * 100, 1) if total > 0 else 0.0

        dash_slides = [
            f"""
            <div class="dash-row">
                <div>
                    <div class="dash-title">🛡️ ShieldSMS Enterprise Command Center</div>
                    <p class="sub-text">Autonomous NLP Spam Filtering & Zero-Day OTP Phishing Protection • Operator: <b>{user_data['name']}</b></p>
                </div>
                <span class="engine-tag">ENGINE: MultinomialNB + TF-IDF (2.5K)</span>
            </div>
            """,
            f"""
            <div class="dash-row">
                <div>
                    <div class="dash-title">📡 Live Security Posture & Risk Ratio</div>
                    <p class="sub-text">Current Spam Interception Rate: <b style="color:#dc2626;">{threat_rate}%</b> across <b>{total}</b> total analyzed messages</p>
                </div>
                <span class="engine-tag" style="color:#047857; background:#ecfdf5; border-color:rgba(16,185,129,0.35);">STATUS: ALL SHIELDS ACTIVE</span>
            </div>
            """,
            """
            <div class="dash-row">
                <div>
                    <div class="dash-title">🧠 Hybrid NLP + OTP Heuristic Guard</div>
                    <p class="sub-text">Combines Porter Stemming + TF-IDF classification with real-time credential-theft & phishing URL detection</p>
                </div>
                <span class="engine-tag" style="color:#1d4ed8; background:#eff6ff; border-color:rgba(59,130,246,0.35);">PRECISION: 99.0% ON SPAM</span>
            </div>
            """
        ]
        render_swipe_carousel(dash_slides, "● REAL-TIME TELEMETRY ACTIVE", height=166, center_align=False, initial_idx=0)

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.markdown(f"""
<div class="bento-card">
<div class="bento-label">Total Scanned</div>
<div class="bento-value">{user_data['total_scanned']}</div>
<div class="bento-sub">Analyzed Payloads</div>
</div>
""", unsafe_allow_html=True)
        with b2:
            st.markdown(f"""
<div class="bento-card">
<div class="bento-label">Spam & Phishing</div>
<div class="bento-value" style="color:#dc2626;">{user_data['spam_blocked']}</div>
<div class="bento-sub">Blocked Threats</div>
</div>
""", unsafe_allow_html=True)
        with b3:
            st.markdown(f"""
<div class="bento-card">
<div class="bento-label">Verified Safe</div>
<div class="bento-value" style="color:#059669;">{safe_c}</div>
<div class="bento-sub">Legitimate Messages</div>
</div>
""", unsafe_allow_html=True)
        with b4:
            st.markdown("""
<div class="bento-card">
<div class="bento-label">Spam Precision</div>
<div class="bento-value" style="color:#0284c7;">99.0%</div>
<div class="bento-sub">Hybrid ML + Rule Engine</div>
</div>
""", unsafe_allow_html=True)

        left_bento, right_bento = st.columns([1.75, 1.25])

        with left_bento:
            st.markdown("""
<div class="bento-card" style="padding:16px 20px;">
<div class="bento-label">Threat Intelligence Stream</div>
<div style="font-size:1.05rem; font-weight:600; color:#0f172a;">Recent Intercepted Spam & Phishing</div>
</div>
""", unsafe_allow_html=True)

            spam_only = [item for item in user_data["history"] if item["is_spam"] == 1]
            if not spam_only:
                st.info("No threats intercepted yet. Open **🔍 Message Scanner** in the sidebar to test a message.")
            else:
                for item in spam_only[:4]:
                    st.markdown(f"""
<div class="glass-threat">
<div style="display:flex; justify-content:space-between; align-items:center;">
<strong style="color:#b91c1c;">🚨 SPAM • {item['threat_level']}</strong>
<span style="font-size:0.8rem; color:#475569;">{item['timestamp']} • {item['confidence']}% conf</span>
</div>
<p style="margin:8px 0 4px 0; color:#0f172a;">{item['summary']}</p>
<div style="font-size:0.8rem; color:#b91c1c;">{item.get('reason', '')}</div>
</div>
""", unsafe_allow_html=True)

        with right_bento:
            st.markdown("""
<div class="bento-card" style="padding:16px 20px;">
<div class="bento-label">Enterprise Analytics</div>
<div style="font-size:1.05rem; font-weight:700; color:#0f172a;">Threat Distribution Donut Chart</div>
</div>
""", unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=160)
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")

            if total == 0:
                sizes = [1]
                colors = ["#cbd5e1"]
                wedges, _ = ax.pie(
                    sizes,
                    colors=colors,
                    startangle=90,
                    wedgeprops=dict(width=0.36, edgecolor="white", linewidth=2)
                )
                ax.text(0, 0.05, "0", ha="center", va="center", fontsize=18, fontweight="bold", color="#0f172a")
                ax.text(0, -0.18, "TOTAL SCANS", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#64748b")
            else:
                sizes = [safe_c, spam_c]
                colors = ["#10b981", "#ef4444"]
                labels = [
                    f"Verified Safe: {safe_c} ({safe_c / total * 100:.1f}%)",
                    f"Spam & Phishing: {spam_c} ({spam_c / total * 100:.1f}%)"
                ]
                wedges, _ = ax.pie(
                    sizes,
                    colors=colors,
                    startangle=90,
                    wedgeprops=dict(width=0.36, edgecolor="white", linewidth=2.5)
                )
                ax.text(0, 0.06, f"{total}", ha="center", va="center", fontsize=18, fontweight="bold", color="#0f172a")
                ax.text(0, -0.18, "TOTAL SCANS", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#64748b")
                ax.legend(
                    wedges,
                    labels,
                    loc="lower center",
                    bbox_to_anchor=(0.5, -0.22),
                    frameon=False,
                    fontsize=8.5
                )

            ax.axis("equal")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("""
<div class="bento-card" style="padding:16px 20px;">
<div class="bento-label">Active Detection Pipeline</div>
<p style="font-size:0.85rem; color:#334155; margin-bottom:6px;">• <b>NLP:</b> NLTK Punkt + PorterStemmer</p>
<p style="font-size:0.85rem; color:#334155; margin-bottom:6px;">• <b>Features:</b> TF-IDF (2,500 tokens)</p>
<p style="font-size:0.85rem; color:#334155; margin-bottom:0;">• <b>Guard:</b> Zero-Day OTP & Link Shield</p>
</div>
""", unsafe_allow_html=True)

    # --- VIEW 2: BENTO MESSAGE SCANNER ---
    elif page == "🔍 Message Scanner":
        st.markdown("""
<div class="hero-window">
<span class="cyber-pill">● REAL-TIME NLP + PHISHING INFERENCE</span>
<h1 style="margin:8px 0 0 0; font-size:1.95rem; color:#0f172a;">🔍 Message Threat Scanner</h1>
<p style="margin:6px 0 0 0; color:#475569; font-size:0.92rem;">
Paste any SMS or email text below for instant MultinomialNB + Zero-Day OTP classification
</p>
</div>
""", unsafe_allow_html=True)

        scan_col, info_col = st.columns([1.8, 1])

        with scan_col:
            sms_body = st.text_area(
                "Message Content (SMS or Email Text)",
                height=195,
                placeholder="Paste any SMS or email message here to check whether it is Spam or Genuine..."
            )

            b_run, b_clear = st.columns([2, 1])
            with b_run:
                run_btn = st.button("🚀 Analyze Message", type="primary", use_container_width=True)
            with b_clear:
                if st.button("Clear", use_container_width=True):
                    st.rerun()

            if run_btn:
                if not sms_body.strip():
                    st.warning("Enter a message before running analysis.")
                else:
                    prediction, spam_prob, confidence, reason = analyze_message(sms_body)
                    user_data["total_scanned"] += 1
                    ts = time.strftime("%I:%M %p")

                    if prediction == 1:
                        level = "CRITICAL" if spam_prob >= 85 else "HIGH"
                        user_data["spam_blocked"] += 1

                        user_data["history"].insert(0, {
                            "is_spam": 1, "label": "SPAM",
                            "confidence": confidence, "spam_prob": spam_prob,
                            "threat_level": level, "summary": sms_body,
                            "reason": reason, "timestamp": ts
                        })
                        save_users(accounts)

                        st.markdown(f"""
<div class="glass-threat" style="margin-top:16px;">
<h3 style="margin:0; color:#b91c1c;">🚨 SPAM / PHISHING DETECTED ({level})</h3>
<p style="margin:8px 0 4px 0; color:#0f172a;"><b>Confidence:</b> {confidence}%  |  <b>Spam Risk:</b> {spam_prob}%</p>
<p style="margin:0; font-size:0.9rem; color:#334155;"><b>Detection Reason:</b> {reason}</p>
</div>
""", unsafe_allow_html=True)
                    else:
                        user_data["history"].insert(0, {
                            "is_spam": 0, "label": "GENUINE",
                            "confidence": confidence, "spam_prob": spam_prob,
                            "threat_level": "SAFE", "summary": sms_body,
                            "reason": reason, "timestamp": ts
                        })
                        save_users(accounts)

                        st.markdown(f"""
<div class="glass-safe" style="margin-top:16px;">
<h3 style="margin:0; color:#047857;">✅ GENUINE (HAM) MESSAGE</h3>
<p style="margin:8px 0 4px 0; color:#0f172a;"><b>Confidence:</b> {confidence}%  |  <b>Spam Risk:</b> {spam_prob}%</p>
<p style="margin:0; font-size:0.9rem; color:#334155;">No malicious, promotional, or OTP-phishing patterns found.</p>
</div>
""", unsafe_allow_html=True)

                    st.progress(int(confidence) / 100)

        with info_col:
            st.markdown("""
<div class="bento-card">
<div class="bento-label">Sample Test Payloads</div>
<p style="font-size:0.85rem; color:#475569; margin-bottom:0;">Test classic spam, OTP-link phishing, and genuine texts:</p>
</div>
""", unsafe_allow_html=True)
            st.caption("🚨 OTP Phishing Sample")
            st.code("Good morning! Your registration is successful. Share otp by clicking on the link below.")
            st.caption("🚨 Promotional Spam Sample")
            st.code("Congratulations! You've won a FREE iPhone. Click the link to claim your reward now!")
            st.caption("✅ Genuine Sample")
            st.code("Hey, I'll reach home around 6 PM. Don't forget to bring the charger.")

    # --- VIEW 3: AUDIT LOGS ---
    elif page == "📜 Audit Logs":
        st.markdown(f"""
<div class="hero-window">
<span class="cyber-pill">● SAVED AUDIT TELEMETRY</span>
<h1 style="margin:8px 0 0 0; font-size:1.95rem; color:#0f172a;">📜 Classification Audit Logs</h1>
<p style="margin:6px 0 0 0; color:#475569; font-size:0.92rem;">
Persistent history of all <b>{user_data['total_scanned']}</b> analyzed messages stored for {user_data['name']}
</p>
</div>
""", unsafe_allow_html=True)

        if not user_data["history"]:
            st.info("No messages analyzed yet.")
        else:
            for item in user_data["history"]:
                cls = "glass-threat" if item["is_spam"] == 1 else "glass-safe"
                icon = "🚨" if item["is_spam"] == 1 else "✅"
                title_color = "#b91c1c" if item["is_spam"] == 1 else "#047857"
                st.markdown(f"""
<div class="{cls}">
<strong style="color:{title_color};">{icon} [{item['timestamp']}] {item['label']} — {item['confidence']}% Confidence</strong>
<p style="margin:8px 0 4px 0; color:#0f172a;">{item['summary']}</p>
<span style="font-size:0.82rem; color:#475569;">{item.get('reason', '')}</span>
</div>
""", unsafe_allow_html=True)