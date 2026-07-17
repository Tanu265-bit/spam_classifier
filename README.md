# 📩 Spam Message Classifier

A machine learning project that classifies SMS messages as **spam** or **ham** (legitimate) using TF-IDF text vectorization and Logistic Regression. Trained and evaluated on the real-world **UCI SMS Spam Collection** dataset (5,169 labeled messages).

## Results

| Metric | Score |
|---|---|
| Accuracy | **97.6%** |
| Precision (spam) | 92.7% |
| Recall (spam) | 87.8% |
| F1 Score (spam) | 90.2% |

![Confusion Matrix](models/confusion_matrix.png)

## Features

- Text preprocessing and feature extraction with **TF-IDF** (unigrams + bigrams)
- **Logistic Regression** classifier with balanced class weights to handle spam/ham imbalance
- Full **EDA + training walkthrough notebook** (`notebooks/spam_classifier.ipynb`)
- Command-line prediction tool for classifying custom messages
- Interactive **Streamlit web app** for live demos
- Clean, modular project structure ready to extend

## Project Structure

```
spam-classifier/
├── app/
│   └── streamlit_app.py       # Web UI for the classifier
├── data/
│   └── spam_dataset.csv       # UCI SMS Spam Collection dataset
├── models/
│   ├── spam_classifier.joblib # Trained model pipeline
│   ├── confusion_matrix.png
│   └── metrics.txt
├── notebooks/
│   └── spam_classifier.ipynb  # EDA, training & evaluation walkthrough
├── src/
│   ├── train.py                # Train and save the model
│   └── predict.py              # CLI tool for classifying messages
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/spam-classifier.git
cd spam-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python src/train.py
```
This trains the classifier on `data/spam_dataset.csv` and saves the pipeline to `models/spam_classifier.joblib`, along with a confusion matrix and metrics summary.

### 4. Classify a message from the command line
```bash
python src/predict.py "Congratulations! You've won a free iPhone, click here to claim now!"
```
Or run it interactively:
```bash
python src/predict.py
```

### 5. Launch the web app
```bash
streamlit run app/streamlit_app.py
```

## How It Works

1. **Data**: Each SMS message is labeled `spam` or `ham`. The dataset is imbalanced (~12.6% spam), which is realistic for this kind of task.
2. **Vectorization**: Messages are converted into numeric features using `TfidfVectorizer` with English stop-word removal and unigram + bigram features (captures short phrases like *"free entry"* or *"click here"*).
3. **Model**: A `LogisticRegression` classifier with `class_weight="balanced"` is trained on the TF-IDF features to correct for the class imbalance.
4. **Evaluation**: The model is evaluated on a held-out 20% test split using accuracy, precision, recall, F1-score, and a confusion matrix.

See `notebooks/spam_classifier.ipynb` for the full walkthrough, including exploratory data analysis and a look at which words most strongly signal spam vs. ham.

## Dataset

This project uses the [UCI SMS Spam Collection dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida, Gómez Hidalgo & Yamakami, 2011), a public collection of 5,574 real SMS messages labeled as spam or legitimate ham.

## Possible Extensions

- Try other models (SVM, Random Forest, or a fine-tuned transformer like DistilBERT) and compare performance
- Add cross-validation and hyperparameter tuning (`GridSearchCV`)
- Deploy the Streamlit app to Streamlit Community Cloud for a live public demo
- Wrap the model in a REST API with FastAPI/Flask
- Add explainability (e.g. SHAP or LIME) to show why a message was flagged

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
