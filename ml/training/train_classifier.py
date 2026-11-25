"""Train and evaluate the supervised task classifier."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "ml" / "dataset" / "tasks.csv"
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "task_classifier.joblib"
METRICS_PATH = PROJECT_ROOT / "ml" / "evaluation" / "classifier_metrics.json"


def train() -> dict[str, object]:
    frame = pd.read_csv(DATASET_PATH)
    if frame.columns.tolist() != ["text", "label"]:
        raise ValueError("Dataset must contain text and label columns.")
    if frame.isnull().any().any():
        raise ValueError("Dataset must not contain missing values.")

    texts = frame["text"].astype(str)
    labels = frame["label"].astype(str)
    test_size = 0.25
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", LinearSVC(random_state=42)),
        ]
    )
    pipeline.fit(train_texts, train_labels)
    predictions = pipeline.predict(test_texts)

    classes = sorted(labels.unique())
    report = classification_report(
        test_labels,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "dataset_size": len(frame),
        "train_size": len(train_texts),
        "test_size": len(test_texts),
        "random_state": 42,
        "model": "TF-IDF + LinearSVC",
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "classification_report": report,
        "labels": classes,
        "confusion_matrix": confusion_matrix(
            test_labels,
            predictions,
            labels=classes,
        ).tolist(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
