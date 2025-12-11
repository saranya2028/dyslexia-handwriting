import streamlit as st
import os, sys
# ensure project 'src' folder is importable
ROOT = os.path.dirname(__file__)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from predict import predict
from gradcam_visualize import run_gradcam
import os

st.title("📘 Dyslexia Detection with Grad-CAM")

uploaded = st.file_uploader("Upload handwriting image")

if uploaded:
    with open("temp.jpg", "wb") as f:
        f.write(uploaded.getbuffer())

    label, prob = predict("temp.jpg")
    st.write("### Prediction:", label)
    st.write("### Confidence:", prob)

    run_gradcam("temp.jpg")

    st.image("outputs/gradcam/gradcam_result.jpg")
