"""
train.py
--------
Trains a spam/ham text classifier using TF-IDF features + Multinomial Naive
Bayes, evaluates it, and saves the trained pipeline to models/spam_classifier.joblib

Run:
    python src/train.py
"""

import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "spam_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_classifier.joblib")
CM_PATH = os.path.join(BASE_DIR, "models", "confusion_matrix.png")


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    return df


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=10,
        )),
    ])


def main():
    print("Loading data...")
    df = load_data()
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    pipeline = build_pipeline()
    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label="spam")
    rec = recall_score(y_test, y_pred, pos_label="spam")
    f1 = f1_score(y_test, y_pred, pos_label="spam")

    print(f"\nAccuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}\n")
    print(classification_report(y_test, y_pred))

    # Save confusion matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    os.makedirs(os.path.dirname(CM_PATH), exist_ok=True)
    plt.savefig(CM_PATH)
    print(f"Confusion matrix saved to {CM_PATH}")

    # Save trained pipeline
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Save metrics summary for README reference
    metrics_path = os.path.join(BASE_DIR, "models", "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F1 Score:  {f1:.4f}\n\n")
        f.write(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
