import streamlit as st
import os

from predict import predict
from report_generator import generate_report
from src.gradcam_visualize import run_gradcam

st.set_page_config(page_title="Dyslexia Detection", layout="centered")

st.title("📘 Dyslexia Detection System")

uploaded_file = st.file_uploader(
    "Upload handwriting image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    temp_path = "temp.jpg"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(uploaded_file, width=600)

    # ✅ Correct unpacking
    label, dys_prob, non_dys_prob = predict(temp_path)

    # 🔒 Absolute safety conversion
    dys_prob = float(dys_prob)
    non_dys_prob = float(non_dys_prob)

    st.subheader(f"Prediction: {label}")

    st.write("### Probabilities")
    st.write(f"Dyslexic: {round(dys_prob * 100, 2)}%")
    st.write(f"Non-dyslexic: {round(non_dys_prob * 100, 2)}%")

    st.progress(dys_prob)

    if st.button("📄 Generate Report"):

        gradcam_path = run_gradcam(temp_path)
        # ✅ Correct parameter order
        report_path = generate_report(
            label,
            dys_prob,
            non_dys_prob,
            gradcam_path
        )

        with open(report_path, "rb") as file:
            st.download_button(
                label="⬇ Download Report",
                data=file,
                file_name="dyslexia_report.pdf",
                mime="application/pdf"
            )
