"""
Shortcut-resistance benchmark.

The audit's central finding was that the reported accuracy is inflated by the
emotion noun appearing in the text: 92.8% of anger rows contain ಕೋಪ, and a
six-rule keyword matcher alone scores ~70%. This script measures that instead of
hiding it, on the same held-out test split used for the headline number.

Conditions:

* ``original``            — the reported baseline.
* ``label_words_masked``  — every emotion noun replaced by ಕ. Is the model reading
  context, or just finding the noun?
* ``keyword_swapped``     — each emotion noun replaced by a noun of a *different*
  class. A context-reading model is barely affected; a keyword matcher collapses.
* ``negation``            — the present emotion noun is negated (ಸಂತೋಷ → ಸಂತೋಷ ಇಲ್ಲ).
  Because this changes the true label, the metric reported is the *flip rate*,
  not accuracy: how often the prediction reacts at all.

Also reports the keyword-only baseline as a scored model.

Usage:
    python scripts/robustness_eval.py [--limit 200] [--model-dir models]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

from agents.logging_utils import log

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from agents import text_utils  # noqa: E402
from agents.evaluation_agent import accuracy_ci  # noqa: E402
from agents.logging_utils import configure_logging  # noqa: E402
from agents.prediction_agent import PredictionAgent  # noqa: E402
from agents.training_agent import git_sha  # noqa: E402

#: Deterministic rotation into a *different* emotion class.
ROTATION = {
    "anger": "happy",
    "disgust": "neutral",
    "fear": "disgust",
    "happy": "sad",
    "neutral": "fear",
    "sad": "anger",
}

WORD_TO_LABEL: Dict[str, str] = {
    word: label for label, words in text_utils.LABEL_KEYWORDS.items() for word in words
}
TARGET_WORD = {
    "anger": text_utils.LABEL_KEYWORDS["anger"][0],
    "disgust": text_utils.LABEL_KEYWORDS["disgust"][0],
    "fear": text_utils.LABEL_KEYWORDS["fear"][0],
    "happy": text_utils.LABEL_KEYWORDS["happy"][0],
    "neutral": text_utils.LABEL_KEYWORDS["neutral"][0],
    "sad": text_utils.LABEL_KEYWORDS["sad"][0],
}


def swap_label_words(text: str) -> str:
    """Replace every emotion noun with the noun of a different class."""
    out: List[str] = []
    for token in text_utils.normalize(text).split():
        label = WORD_TO_LABEL.get(token)
        out.append(TARGET_WORD[ROTATION[label]] if label else token)
    return " ".join(out)


def negate_label_words(text: str) -> str:
    """Negate each emotion noun with ಇಲ್ಲ (Kannada 'no / not')."""
    out: List[str] = []
    for token in text_utils.normalize(text).split():
        out.append(token)
        if token in WORD_TO_LABEL:
            out.append("ಇಲ್ಲ")
    return " ".join(out)


def load_test_split(path: str, limit: int = 0) -> Tuple[List[str], List[str]]:
    if not os.path.exists(path):
        raise SystemExit(
            f"[robustness] {path} not found. Run `python train.py` first — it writes the held-out split."
        )
    texts, labels = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            texts.append(record["text"])
            labels.append(record["label"])
    if limit:
        texts, labels = texts[:limit], labels[:limit]
    return texts, labels


def score_condition(agent: PredictionAgent, texts: List[str], labels: List[str]) -> Dict[str, object]:
    results = agent.predict_texts(texts)
    predictions = [r["sentiment"] for r in results]
    valid = [(p, y) for p, y in zip(predictions, labels) if p is not None]
    if not valid:
        return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0}
    preds, truths = zip(*valid)
    classes = list(agent.classes)
    return {
        "n": len(valid),
        "accuracy": round(float(accuracy_score(truths, preds)), 4),
        "macro_f1": round(float(f1_score(truths, preds, average="macro", labels=classes, zero_division=0)), 4),
        "accuracy_ci95": accuracy_ci(np.asarray(truths), np.asarray(preds), n_boot=400),
        "unreadable": len(predictions) - len(valid),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Shortcut-resistance benchmark for the shipped model.")
    parser.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    parser.add_argument("--artifacts", default=os.path.join(ROOT_DIR, "artifacts"))
    parser.add_argument("--limit", type=int, default=0, help="use only the first N test rows (0 = all)")
    args = parser.parse_args(argv)
    configure_logging()

    texts, labels = load_test_split(os.path.join(args.artifacts, "test_split.jsonl"), args.limit)
    log.info(f"[robustness] {len(texts)} held-out rows")

    agent = PredictionAgent(model_dir=args.model_dir)

    conditions = [
        ("original", "unmodified held-out text", texts),
        ("label_words_masked", "emotion nouns replaced by ಕ", [text_utils.mask_label_words(t) for t in texts]),
        ("keyword_swapped", "emotion nouns replaced by a different class", [swap_label_words(t) for t in texts]),
    ]

    rows: List[Dict[str, object]] = []
    for name, description, variants in conditions:
        log.info(f"[robustness] condition: {name}")
        scored = score_condition(agent, variants, labels)
        rows.append({"condition": name, "description": description, **scored})
        log.info(f"    accuracy={scored['accuracy']:.4f} macro_f1={scored['macro_f1']:.4f}")

    # Negation changes the ground truth, so measure reaction, not accuracy.
    negated = [negate_label_words(t) for t in texts]
    original_results = agent.predict_texts(texts)
    negated_results = agent.predict_texts(negated)
    has_label_word = [text_utils.contains_label_word(t) for t in texts]
    comparable = [
        (orig["sentiment"], neg["sentiment"])
        for orig, neg, flag in zip(original_results, negated_results, has_label_word)
        if flag and orig["sentiment"] and neg["sentiment"]
    ]
    flip_rate = (
        sum(1 for before, after in comparable if before != after) / len(comparable) if comparable else 0.0
    )
    log.info(f"[robustness] negation flip rate: {flip_rate:.4f} over {len(comparable)} rows")

    keyword_predictions = [text_utils.keyword_predict(t)[0] for t in texts]
    keyword_row = {
        "accuracy": round(float(accuracy_score(labels, keyword_predictions)), 4),
        "macro_f1": round(float(f1_score(labels, keyword_predictions, average="macro", zero_division=0)), 4),
    }

    original_row = next(r for r in rows if r["condition"] == "original")
    masked_row = next(r for r in rows if r["condition"] == "label_words_masked")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "n": len(texts),
        "conditions": rows,
        "keyword_baseline": keyword_row,
        "negation": {"n": len(comparable), "flip_rate": round(float(flip_rate), 4)},
        "shortcut_delta": round(float(original_row["accuracy"] - masked_row["accuracy"]), 4),
    }

    out_path = os.path.join(args.artifacts, "robustness.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    log.info(f"[robustness] written to {out_path}")

    metrics_path = os.path.join(args.artifacts, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as handle:
            metrics = json.load(handle)
        metrics["robustness"] = payload
        metrics.setdefault("models", {})["keyword"] = {
            **keyword_row,
            "accuracy_ci95": accuracy_ci(np.asarray(labels), np.asarray(keyword_predictions), n_boot=400),
            "n": len(labels),
            "weighted_f1": round(
                float(f1_score(labels, keyword_predictions, average="weighted", zero_division=0)), 4
            ),
        }
        with open(metrics_path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        log.info(f"[robustness] merged into {metrics_path}")

    log.info("\nCondition                 Accuracy   Macro F1")
    log.info("-" * 46)
    for row in rows:
        log.info(f"{row['condition']:<24} {row['accuracy']:.4f}    {row['macro_f1']:.4f}")
    log.info(f"{'keyword rules (baseline)':<24} {keyword_row['accuracy']:.4f}    {keyword_row['macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
