import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_message


st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Detection System")
st.caption("An ML-powered application to identify spam and legitimate SMS messages.")

st.divider()

st.subheader("Check Your SMS")

message = st.text_area(
    "Enter your message below:",
    placeholder="Example: Congratulations! You won a free prize.",
    height=130
)

if st.button("🔍 Analyze Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        result = predict_message(message)

        prediction = result["prediction"]
        confidence = result["confidence"]

        st.divider()
        st.subheader("Analysis Result")

        if prediction == "spam":
            st.error("🚨 SPAM MESSAGE DETECTED")

        else:
            st.success("✅ LEGITIMATE MESSAGE (HAM)")

        st.write(f"**Prediction:** {prediction.upper()}")
        st.write(f"**Model confidence:** {confidence}%")

        st.progress(confidence / 100)

st.divider()

st.subheader("Try Example Messages")

examples = [
    "Hey, are you coming to college tomorrow?",
    "Congratulations! You won a free prize. Call now!",
    "Are we meeting at 5 PM today?"
]

for example in examples:
    st.code(example)

st.divider()

with st.expander("How does this application work?"):
    st.write("""
    1. The user enters an SMS message.
    2. TF-IDF converts the text into numerical features.
    3. Multinomial Naive Bayes classifies the message.
    4. The application displays the predicted category and
       the model's estimated confidence.
    """)

st.caption("Built using Python, Scikit-learn, TF-IDF and Streamlit.")