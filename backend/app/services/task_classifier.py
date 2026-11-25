"""Load and use the supervised task classifier."""

import json
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "task_classifier.joblib"
METRICS_PATH = PROJECT_ROOT / "ml" / "evaluation" / "classifier_metrics.json"


class TaskClassifier:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

    def classify(self, text: str) -> str:
        if self.model is None:
            raise FileNotFoundError("Train the task classifier before using it.")
        return str(self.model.predict([text])[0])

    def metrics(self) -> dict[str, object]:
        if not METRICS_PATH.exists():
            raise FileNotFoundError("Classifier metrics have not been generated.")
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
