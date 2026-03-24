import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from datetime import datetime

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="PneumoScan AI", layout="centered")

# -----------------------------
# Session State (History)
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_model.keras")

model = load_model()

# -----------------------------
# Prediction Function
# -----------------------------
def predict(image):
    image = image.resize((150, 150))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    pred = model.predict(image)
    class_index = np.argmax(pred, axis=1)[0]
    prob = float(np.max(pred))

    return class_index, prob

# -----------------------------
# Download Report (TXT)
# -----------------------------
def generate_report(result, prob):
    time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""
PneumoScan AI Report
----------------------------
Date: {time}
Prediction: {result}
Confidence: {round(prob*100, 2)}%
----------------------------
"""

    return report

# -----------------------------
# UI
# -----------------------------
st.title("🫁 PneumoScan AI")
st.caption("Smart Pneumonia Detection from Chest X-rays")

uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

    if st.button("🔍 Analyze"):
        with st.spinner("Analyzing..."):
            class_index, prob = predict(image)
            result = "Pneumonia" if class_index == 1 else "Normal"

            # Result Display
            if result == "Pneumonia":
                st.error(f"⚠️ Detected: {result}")
            else:
                st.success(f"✅ Detected: {result}")

            st.info(f"📊 Confidence: {round(prob*100, 2)}%")

            # Save to history
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "result": result,
                "confidence": round(prob*100, 2)
            })

            # Download Report
            report = generate_report(result, prob)

            st.download_button(
                label="📄 Download Report",
                data=report,
                file_name="pneumoscan_report.txt",
                mime="text/plain"
            )

# -----------------------------
# History Section
# -----------------------------
if st.session_state.history:
    st.markdown("### 🧾 Prediction History")

    for item in reversed(st.session_state.history[-5:]):
        st.write(f"{item['time']} - {item['result']} ({item['confidence']}%)")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("⚡ Powered by Deep Learning | Built with Streamlit")