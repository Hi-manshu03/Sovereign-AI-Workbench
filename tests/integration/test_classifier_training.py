"""Integration test for supervised classifier training."""

from backend.app.services.task_classifier import TaskClassifier
from ml.training.train_classifier import train


def test_classifier_training_and_prediction() -> None:
    metrics = train()

    assert metrics["dataset_size"] >= 48
    assert 0.5 <= float(metrics["accuracy"]) <= 1.0
    assert len(metrics["labels"]) == 4
    assert metrics["confusion_matrix"]

    classifier = TaskClassifier()
    label = classifier.classify("Write Python code to analyze a CSV file")
    assert label in metrics["labels"]
