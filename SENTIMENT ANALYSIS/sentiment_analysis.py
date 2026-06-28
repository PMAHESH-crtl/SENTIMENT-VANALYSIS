import argparse
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
CONFUSION_PATH = RESULTS_DIR / "confusion_matrix.png"


def ensure_directories():
    for path in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_csv_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV file must contain 'text' and 'label' columns.")
    df = df.dropna(subset=["text", "label"]).copy()
    return df["text"].astype(str).tolist(), df["label"].astype(str).tolist()


def load_nltk_movie_reviews():
    import nltk
    from nltk.corpus import movie_reviews

    nltk.download("movie_reviews", quiet=True)
    texts = []
    labels = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            texts.append(movie_reviews.raw(fileid))
            labels.append(category)
    return texts, labels


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.9)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def save_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=["pos", "neg"])

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        f.write("Accuracy: {:.4f}\n".format(acc))
        f.write("Weighted F1: {:.4f}\n\n".format(f1))
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix (pos, neg):\n")
        f.write(str(cm))

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["pos", "neg"])
    plt.yticks([0, 1], ["pos", "neg"])
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white")
    plt.tight_layout()
    plt.savefig(CONFUSION_PATH)
    plt.close()

    print("Saved metrics to:", METRICS_PATH)
    print("Saved confusion matrix to:", CONFUSION_PATH)


def train(csv_path: Path = None):
    ensure_directories()
    if csv_path and csv_path.exists():
        print(f"Loading training data from {csv_path}")
        texts, labels = load_csv_data(csv_path)
    else:
        print("No CSV provided or CSV not found. Loading NLTK movie_reviews fallback data.")
        texts, labels = load_nltk_movie_reviews()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("Training complete.")
    save_metrics(y_test, y_pred)
    joblib.dump(pipeline, MODEL_PATH)
    print("Saved trained model to:", MODEL_PATH)


def predict(text: str):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found. Run training first with --train or provide a trained model at {MODEL_PATH}."
        )
    pipeline = joblib.load(MODEL_PATH)
    prediction = pipeline.predict([text])[0]
    probabilities = pipeline.predict_proba([text])[0]
    print("Text:", text)
    print("Predicted sentiment:", prediction)
    print("Probability (pos, neg):", probabilities.tolist())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and run sentiment analysis with TF-IDF + Logistic Regression."
    )
    parser.add_argument("--train", action="store_true", help="Train the sentiment model.")
    parser.add_argument("--csv", type=str, default=None, help="Path to a CSV file with text,label columns.")
    parser.add_argument("--predict", type=str, default=None, help="Predict sentiment for a custom text string.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.train:
        csv_path = Path(args.csv) if args.csv else None
        train(csv_path)
    if args.predict:
        predict(args.predict)
    if not args.train and not args.predict:
        print("No action requested. Use --train to train or --predict to infer text sentiment.")


if __name__ == "__main__":
    main()
