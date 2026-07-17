"""
predict.py
----------
Loads the trained model and classifies new messages as spam or ham.

Usage:
    python src/predict.py "Congratulations! You won a free iPhone, click here"
    python src/predict.py   (interactive mode, no arguments)
"""

import sys
import os
import joblib

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_classifier.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Please run 'python src/train.py' first.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def classify(model, message: str):
    prediction = model.predict([message])[0]
    proba = model.predict_proba([message])[0]
    classes = model.named_steps["clf"].classes_
    spam_idx = list(classes).index("spam")
    confidence = proba[spam_idx] if prediction == "spam" else 1 - proba[spam_idx]
    return prediction, confidence


def main():
    model = load_model()

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        label, confidence = classify(model, message)
        print(f"\nMessage: {message}")
        print(f"Prediction: {label.upper()} (confidence: {confidence:.2%})\n")
    else:
        print("Spam Classifier - interactive mode (type 'quit' to exit)\n")
        while True:
            message = input("Enter a message: ").strip()
            if message.lower() in ("quit", "exit"):
                break
            if not message:
                continue
            label, confidence = classify(model, message)
            print(f"-> {label.upper()} (confidence: {confidence:.2%})\n")


if __name__ == "__main__":
    main()
