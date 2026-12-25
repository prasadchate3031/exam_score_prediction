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

# ==========================================
# CUSTOM CSS (SHADOWS, EFFECTS & LAYOUT)
# ==========================================
st.markdown(
    """
    <style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #f0f4ff 0%, #f8fafc 45%, #eef2ff 100%);
    }

    /* Hide default Streamlit header/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero Banner */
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

    /* Section Cards with Soft Shadows */
    .section-card {
        background: #ffffff;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        border: 1px solid rgba(226, 232, 240, 0.8);
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.06),
                    0 4px 10px -2px rgba(15, 23, 42, 0.03);
        margin-bottom: 1.25rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .section-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 32px -6px rgba(15, 23, 42, 0.1),
                    0 6px 12px -3px rgba(15, 23, 42, 0.04);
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

    /* Style the Form Container itself */
    div[data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 18px 40px -10px rgba(15, 23, 42, 0.08);
    }

    /* Predict Button */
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
    div.stFormSubmitButton > button:active {
        transform: translateY(0px);
    }

    /* Result Display Card */
    .result-card {
        background: #ffffff;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        border: 1px solid #e2e8f0;
        box-shadow: 0 20px 45px -12px rgba(79, 70, 229, 0.2);
        margin-top: 1.5rem;
        animation: fadeInUp 0.5s ease-out;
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

    /* Subtle Entry Animation */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(14px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Badge Pills for Model Info */
    .info-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(4px);
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top:
