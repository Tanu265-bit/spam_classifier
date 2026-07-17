"""
streamlit_app.py
-----------------
A simple web UI for the spam classifier, built with Streamlit.

Run:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import joblib
import streamlit as st

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_classifier.joblib")

st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Please run `python src/train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def classify(model, message: str):
    prediction = model.predict([message])[0]
    proba = model.predict_proba([message])[0]
    classes = model.named_steps["clf"].classes_
    spam_idx = list(classes).index("spam")
    confidence = proba[spam_idx] if prediction == "spam" else 1 - proba[spam_idx]
    return prediction, confidence


def main():
    st.title("📩 Spam Message Classifier")
    st.write(
        "A machine learning model (TF-IDF + Logistic Regression) trained on the "
        "UCI SMS Spam Collection dataset to detect spam messages."
    )

    model = load_model()

    message = st.text_area(
        "Enter a message to classify:",
        placeholder="e.g. Congratulations! You've won a free prize, click here to claim...",
        height=120,
    )

    examples = st.selectbox(
        "...or try an example:",
        [
            "",
            "Congratulations! You've won a $1000 gift card. Click here to claim now!",
            "Hey, are we still on for dinner tonight?",
            "URGENT: Your account has been suspended, verify immediately at bit.ly/verify",
            "Can you send me the meeting notes from earlier?",
        ],
    )
    if examples:
        message = examples

    if st.button("Classify", type="primary") and message.strip():
        label, confidence = classify(model, message)
        if label == "spam":
            st.error(f"🚨 **SPAM** (confidence: {confidence:.1%})")
        else:
            st.success(f"✅ **HAM (not spam)** (confidence: {confidence:.1%})")

    st.divider()
    st.caption(
        "Model: TF-IDF vectorizer + Logistic Regression | "
        "Trained on 5,169 real SMS messages | ~97.6% test accuracy"
    )


if __name__ == "__main__":
    main()
