import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Exam Score Predictor | SVR",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f0f4ff 0%, #f8fafc 45%, #eef2ff 100%);
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.hero-card {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #ec4899 100%);
    padding: 2.2rem 2.5rem;
    border-radius: 20px;
    color: white;
    box-shadow: 0 20px 40px -12px rgba(79, 70, 229, 0.35);
    margin-bottom: 2rem;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.hero-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 25px 50px -12px rgba(79, 70, 229, 0.45);
}
.hero-title {
    font-size: 2.3rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 1.05rem;
    opacity: 0.92;
    margin: 0;
    font-weight: 400;
}

.card-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.card-caption {
    font-size: 0.85rem;
    color: #64748b;
    margin-bottom: 1rem;
}

div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.95);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 18px 40px -10px rgba(15, 23, 42, 0.08);
}

div.stFormSubmitButton > button {
    width: 100%;
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
    color: #ffffff !important;
    font-weight: 700;
    font-size: 1.05rem;
    padding: 0.85rem 1.5rem;
    border: none;
    border-radius: 12px;
    box-shadow: 0 10px 20px -5px rgba(79, 70, 229, 0.45);
    transition: all 0.25s ease;
    margin-top: 0.75rem;
}
div.stFormSubmitButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 28px -5px rgba(79, 70, 229, 0.55);
    background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%);
}

.result-card {
    background: #ffffff;
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    border: 1px solid #e2e8f0;
    box-shadow: 0 20px 45px -12px rgba(79, 70, 229, 0.2);
    margin-top: 1.5rem;
}
.result-label {
    font-size: 0.9rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b;
    margin-bottom: 0.4rem;
}
.result-score {
    font-size: 3.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4f46e5, #9333ea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin: 0.2rem 0;
}
.result-badge {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.6rem;
}

.info-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(4px);
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 0.4rem;
    margin-top: 0.8rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================
MODEL_PATH = "svm.pkl"


@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model(MODEL_PATH)

# ==========================================
# CATEGORICAL ENCODING MAPPINGS
# ==========================================
GENDER_MAP = {"Female": 0, "Male": 1, "Other": 2}
COURSE_MAP = {
    "Diploma": 0,
    "B.Sc": 1,
    "B.Com": 2,
    "B.A": 3,
    "BBA": 4,
    "BCA": 5,
    "B.Tech": 6,
}
INTERNET_MAP = {"No": 0, "Yes": 1}
SLEEP_QUALITY_MAP = {"Poor": 0, "Average": 1, "Good": 2}
STUDY_METHOD_MAP = {
    "Self-Study": 0,
    "Coaching": 1,
    "Online Videos": 2,
    "Group Study": 3,
    "Mixed": 4,
}
FACILITY_MAP = {"Low": 0, "Medium": 1, "High": 2}
DIFFICULTY_MAP = {"Easy": 0, "Moderate": 1, "Hard": 2}

# ==========================================
# HERO SECTION
# ==========================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🎓 Student Exam Score Predictor</div>
        <p class="hero-subtitle">
            Enter student habits, academic background, and exam conditions to estimate performance using a Support Vector Regression (SVR) model.
        </p>
        <div>
            <span class="info-pill">⚙️ Model: svm.pkl</span>
            <span class="info-pill">🧠 Algorithm: SVR (RBF Kernel)</span>
            <span class="info-pill">📊 Features: 11</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error(
        f"Model file `{MODEL_PATH}` was not found in the current directory. "
        "Please place `svm.pkl` in the same folder as `app.py` and refresh."
    )
    st.stop()

# ==========================================
# INPUT FORM
# ==========================================
with st.form("prediction_form"):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            '<div class="card-header">👤 Student Profile</div>'
            '<div class="card-caption">Basic demographic and enrollment details</div>',
            unsafe_allow_html=True,
        )
        age = st.number_input("Age", min_value=15, max_value=40, value=20, step=1)
        gender = st.selectbox("Gender", list(GENDER_MAP.keys()))
        course = st.selectbox("Course", list(COURSE_MAP.keys()))
        internet_access = st.radio(
            "Internet Access", list(INTERNET_MAP.keys()), horizontal=True, index=1
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="card-header">🏫 Environment & Exam</div>'
            '<div class="card-caption">Facilities and perceived paper difficulty</div>',
            unsafe_allow_html=True,
        )
        facility_rating = st.select_slider(
            "Facility Rating", options=list(FACILITY_MAP.keys()), value="Medium"
        )
        exam_difficulty = st.select_slider(
            "Exam Difficulty", options=list(DIFFICULTY_MAP.keys()), value="Moderate"
        )

    with col2:
        st.markdown(
            '<div class="card-header">📚 Study Habits</div>'
            '<div class="card-caption">Preparation effort, attendance, and method</div>',
            unsafe_allow_html=True,
        )
        study_hours = st.slider(
            "Daily Study Hours", min_value=0.0, max_value=12.0, value=4.5, step=0.5
        )
        class_attendance = st.slider(
            "Class Attendance (%)", min_value=0.0, max_value=100.0, value=82.0, step=1.0
        )
        study_method = st.selectbox("Study Method", list(STUDY_METHOD_MAP.keys()))

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="card-header">😴 Sleep & Wellbeing</div>'
            '<div class="card-caption">Rest duration and sleep quality</div>',
            unsafe_allow_html=True,
        )
        sleep_hours = st.slider(
            "Sleep Hours per Night", min_value=3.0, max_value=12.0, value=7.0, step=0.5
        )
        sleep_quality = st.select_slider(
            "Sleep Quality", options=list(SLEEP_QUALITY_MAP.keys()), value="Good"
        )

    submitted = st.form_submit_button("✨ Predict Exam Score")

# ==========================================
# PREDICTION & OUTPUT
# ==========================================
if submitted:
    input_data = pd.DataFrame(
        [
            {
                "age": age,
                "gender": GENDER_MAP[gender],
                "course": COURSE_MAP[course],
                "study_hours": study_hours,
                "class_attendance": class_attendance,
                "internet_access": INTERNET_MAP[internet_access],
                "sleep_hours": sleep_hours,
                "sleep_quality": SLEEP_QUALITY_MAP[sleep_quality],
                "study_method": STUDY_METHOD_MAP[study_method],
                "facility_rating": FACILITY_MAP[facility_rating],
                "exam_difficulty": DIFFICULTY_MAP[exam_difficulty],
            }
        ]
    )

    try:
        prediction = float(model.predict(input_data)[0])
        score = max(0.0, min(100.0, prediction))

        if score >= 80:
            badge_text = "Excellent Performance"
            badge_bg = "#dcfce7"
            badge_color = "#166534"
        elif score >= 60:
            badge_text = "Good Standing"
            badge_bg = "#e0e7ff"
            badge_color = "#3730a3"
        elif score >= 40:
            badge_text = "Average — Room to Improve"
            badge_bg = "#fef3c7"
            badge_color = "#92400e"
        else:
            badge_text = "Needs Attention"
            badge_bg = "#fee2e2"
            badge_color = "#991b1b"

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Exam Score</div>
                <div class="result-score">{score:.2f}</div>
                <span class="result-badge" style="background:{badge_bg}; color:{badge_color};">
                    {badge_text}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(score / 100.0)

        with st.expander("🔍 View Encoded Input Features Sent to Model"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
