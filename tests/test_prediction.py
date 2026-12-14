"""Inference contract: rejection, alignment, calibration and uncertainty.

No MuRIL download is required — probability computation is stubbed.
"""

import numpy as np
import pytest

from agents.prediction_agent import PredictionAgent

CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def make_agent(proba=None, weight=0.5, temperature=1.0):
    agent = PredictionAgent.__new__(PredictionAgent)
    agent.classes = list(CLASSES)
    agent.tfidf_weight = weight
    agent.temperature = temperature
    agent.max_length = 128
    agent.abstain_threshold = 0.45
    agent.abstain_margin = 0.10
    agent.metadata = {}
    rows = proba if proba is not None else np.full((1, 6), 1 / 6)

    calls = {"n": 0}

    def fake_proba(texts):
        calls["n"] += len(texts)
        if rows.shape[0] == len(texts):
            return rows
        return np.tile(rows[0], (len(texts), 1))

    agent._predict_proba = fake_proba  # type: ignore[assignment]
    agent.calls = calls
    return agent


def test_non_kannada_is_rejected_not_classified():
    agent = make_agent()
    results = agent.predict_texts(["hello this is english text", "", "nan", "ಅ"])
    assert all(r["sentiment"] is None for r in results)
    assert results[0]["status"] == "no_kannada_text"
    assert results[1]["status"] == "empty"
    assert results[3]["status"] == "too_short"
    assert agent.calls["n"] == 0  # the model was never consulted


def test_kannada_returns_full_schema():
    proba = np.array([[0.02, 0.02, 0.03, 0.85, 0.05, 0.03]])
    agent = make_agent(proba)
    result = agent.predict_texts(["ನಾನು ಇಂದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದ್ದೇನೆ"])[0]
    assert result["sentiment"] == "happy"
    assert result["status"] == "ok"
    assert 0.0 <= result["confidence"] <= 100.0
    assert set(result["probabilities"]) == set(CLASSES)
    assert abs(sum(result["probabilities"].values()) - 100.0) < 0.1
    assert max(result["probabilities"], key=result["probabilities"].get) == result["sentiment"]


def test_flat_distribution_is_flagged_uncertain():
    agent = make_agent(np.array([[1 / 6] * 6]))
    result = agent.predict_texts(["ಇಂದು ಹವಾಮಾನ ಸಾಮಾನ್ಯವಾಗಿದೆ"])[0]
    assert result["status"] == "uncertain"
    assert result["is_uncertain"] is True


def test_mixed_batch_keeps_positions():
    proba = np.array([[0.05, 0.05, 0.05, 0.7, 0.1, 0.05], [0.05, 0.05, 0.05, 0.1, 0.7, 0.05]])
    agent = make_agent(proba)
    results = agent.predict_texts(["ಮೊದಲನೆಯ ಸಂತೋಷ", "hello", "ಎರಡನೆಯ ತಟಸ್ಥ"])
    assert results[0]["sentiment"] == "happy"
    assert results[1]["sentiment"] is None
    assert results[2]["sentiment"] == "neutral"


def test_to_rows_flattens_probability_dict():
    agent = make_agent(np.array([[0.02, 0.02, 0.03, 0.85, 0.05, 0.03]]))
    rows = PredictionAgent.to_rows(agent.predict_texts(["ನಾನು ಸಂತೋಷವಾಗಿದ್ದೇನೆ"]))
    assert rows[0]["sentiment"] == "happy"
    assert "p_happy" in rows[0]
    assert not any(isinstance(v, dict) for v in rows[0].values())


@pytest.mark.parametrize("text", ["", "hello", "12345"])
def test_explain_on_unreadable_input_is_safe(text):
    agent = make_agent()
    out = agent.explain_text(text)
    assert out["words"] == []
