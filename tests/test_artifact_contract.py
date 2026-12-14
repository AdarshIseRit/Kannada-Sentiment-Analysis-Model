"""The shipped bundle must be self-consistent, or inference is garbage."""

import json
import os

import joblib
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(MODELS, "metadata.json")),
    reason="models not trained yet (run `python train.py`)",
)


def test_all_artifacts_present():
    for name in ("model_tfidf.pkl", "model_muril.pkl", "tfidf_vectorizer.pkl", "label_encoder.pkl", "metadata.json"):
        assert os.path.exists(os.path.join(MODELS, name)), name


def test_label_encoder_and_metadata_agree():
    encoder = joblib.load(os.path.join(MODELS, "label_encoder.pkl"))
    with open(os.path.join(MODELS, "metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert len(encoder.classes_) == 6
    assert list(metadata["classes"]) == [str(c) for c in encoder.classes_]
    assert metadata["max_length"] >= 128
    assert 0.0 <= metadata["tfidf_weight"] <= 1.0
    assert metadata["temperature"] > 0


def test_muril_head_matches_embedding_size():
    model = joblib.load(os.path.join(MODELS, "model_muril.pkl"))
    assert model.coef_.shape[1] == 768
    assert model.coef_.shape[0] == 6


def test_tfidf_head_matches_vectorizer():
    vectorizer = joblib.load(os.path.join(MODELS, "tfidf_vectorizer.pkl"))
    model = joblib.load(os.path.join(MODELS, "model_tfidf.pkl"))
    matrix = vectorizer.transform(["ನಾನು ಸಂತೋಷವಾಗಿದ್ದೇನೆ"])
    assert matrix.shape[1] == model.coef_.shape[1]
    assert np.isfinite(model.predict_proba(matrix)).all()


def test_metrics_json_matches_metadata():
    with open(os.path.join(MODELS, "metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    metrics_path = os.path.join(ROOT, "artifacts", "metrics.json")
    if not os.path.exists(metrics_path):
        pytest.skip("metrics.json not generated yet")
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)
    assert metrics["models"]["ensemble"]["accuracy"] == pytest.approx(metadata["metrics"]["accuracy"], abs=1e-6)
    assert metrics["config"]["tfidf_weight"] == metadata["tfidf_weight"]
