"""End-to-end smoke test with a stand-in feature extractor (no MuRIL download)."""

import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.data_agent import DataAgent
from agents.evaluation_agent import EvaluationAgent, apply_temperature, fit_temperature
from agents.orchestrator_agent import OrchestratorAgent
from agents.training_agent import TrainingAgent


class DummyFeatureAgent:
    """TF-IDF is real; embeddings are deterministic random vectors."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        self.model_name = "dummy"
        self.max_length = 8
        self.pooling = "mean"
        self.max_features = 500

    def fit_transform_tfidf(self, texts):
        return self.vectorizer.fit_transform(texts)

    def transform_tfidf(self, texts):
        return self.vectorizer.transform(texts)

    def extract_muril_embeddings(self, texts, **kwargs):
        rng = np.random.default_rng(abs(hash(tuple(texts))) % (2**32))
        return rng.normal(size=(len(texts), 16)).astype(np.float32)

    def describe(self):
        return {"muril_model": "dummy", "max_length": 8, "pooling": "mean"}


def build_rows(n_per_class=20):
    templates = {
        "happy": "ನಾನು ಇಂದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದ್ದೇನೆ ಮತ್ತು ನಗುತ್ತಿದ್ದೇನೆ",
        "sad": "ನನಗೆ ತುಂಬಾ ದುಃಖವಾಗಿದೆ ಮತ್ತು ಅಳುತ್ತಿದ್ದೇನೆ",
        "anger": "ಇದು ನನಗೆ ತುಂಬಾ ಕೋಪ ತರುತ್ತದೆ",
    }
    rows = []
    for label, sentence in templates.items():
        for i in range(n_per_class):
            rows.append({"kannada_text": f"{sentence} ಸಂಖ್ಯೆ {i}", "sentiment": label})
    return pd.DataFrame(rows)


@pytest.fixture()
def project(tmp_path):
    data_path = tmp_path / "toy.csv"
    build_rows().to_csv(data_path, index=False, encoding="utf-8")
    return {
        "data": str(data_path),
        "models": str(tmp_path / "models"),
        "artifacts": str(tmp_path / "artifacts"),
    }


def test_pipeline_writes_metrics_and_metadata(project):
    orchestrator = OrchestratorAgent(
        data_path=project["data"],
        model_dir=project["models"],
        output_dir=project["artifacts"],
        test_size=0.2,
        val_size=0.1,
        feature_agent=DummyFeatureAgent(),
        training_agent=TrainingAgent(model_save_dir=project["models"], max_iter=200),
        evaluation_agent=EvaluationAgent(output_dir=project["artifacts"]),
        data_agent=DataAgent(project["data"], export_csv=False),
    )
    metrics = orchestrator.run_training_pipeline()

    assert metrics["split"]["test"] > 0
    assert 0.0 <= metrics["models"]["ensemble"]["accuracy"] <= 1.0
    assert metrics["models"]["ensemble"]["accuracy"] > 0.0
    assert "keyword" in metrics["models"]
    assert len(metrics["per_class"]) == 3

    metrics_path = os.path.join(project["artifacts"], "metrics.json")
    assert os.path.exists(metrics_path)
    with open(metrics_path, encoding="utf-8") as handle:
        stored = json.load(handle)
    assert set(stored["models"]) >= {"tfidf", "muril", "ensemble"}

    metadata_path = os.path.join(project["models"], "metadata.json")
    assert os.path.exists(metadata_path)
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["classes"] == sorted(metadata["classes"])


def test_temperature_scaling_is_identity_safe():
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    y = np.array([0, 1, 2])
    temperature = fit_temperature(proba, y)
    assert 0.25 <= temperature <= 5.1
    calibrated = apply_temperature(proba, temperature)
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    assert np.allclose(apply_temperature(proba, 1.0), proba)
