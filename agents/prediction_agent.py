"""
Inference.

Audited problems fixed here:

* **Empty / non-Kannada input no longer produces a confident emotion.** Rows
  whose cleaned text has no Kannada are returned with ``sentiment=None`` and a
  ``status`` explaining why (``empty``, ``no_kannada_text``, ``too_short``).
  Previously ``""``, ``"hello this is english"`` and ``"I am very happy today"``
  all returned ``disgust`` at 21.2%.
* **Class order is aligned explicitly.** Both heads' ``classes_`` are mapped onto
  the label encoder's order before blending; a missing class cannot silently
  shift every label.
* **No hardcoded hyper-parameters.** The blend weight, temperature,
  ``max_length``, pooling and MuRIL checkpoint come from
  ``models/metadata.json``; the old ``0.35/0.65`` and ``max_length=64`` literals
  are gone.
* **Calibrated, abstaining output.** The blend is temperature-scaled and marked
  ``uncertain`` when the top probability or the margin is too small.
* **Word-level explanations** (occlusion) are available for the UI.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import torch

from agents import text_utils
from agents.evaluation_agent import align_probabilities, apply_temperature
from agents.logging_utils import log

DEFAULT_METADATA: Dict[str, Any] = {
    "muril_model": "google/muril-base-cased",
    "max_length": 128,
    "pooling": "mean",
    "tfidf_weight": 0.5,
    "temperature": 1.0,
    "abstain_threshold": 0.45,
    "abstain_margin": 0.10,
}

REQUIRED_FILES = (
    "model_tfidf.pkl",
    "model_muril.pkl",
    "tfidf_vectorizer.pkl",
    "label_encoder.pkl",
)


class PredictionAgent:
    """Loads the saved bundle and predicts emotions for Kannada text."""

    def __init__(self, model_dir: str = "models", device: Optional[str] = None) -> None:
        self.model_dir = model_dir

        missing = [name for name in REQUIRED_FILES if not os.path.exists(os.path.join(model_dir, name))]
        if missing:
            raise FileNotFoundError(
                f"[PredictionAgent] Missing model artifacts in '{model_dir}': {', '.join(missing)}. "
                "Run `python train.py` first."
            )

        log.info(f"[PredictionAgent] Loading models from: {model_dir}")
        self.model_tfidf = joblib.load(os.path.join(model_dir, "model_tfidf.pkl"))
        self.model_muril = joblib.load(os.path.join(model_dir, "model_muril.pkl"))
        self.tfidf_vectorizer = joblib.load(os.path.join(model_dir, "tfidf_vectorizer.pkl"))
        self.label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))

        self.metadata = self._load_metadata()
        self.classes: List[str] = [str(c) for c in self.label_encoder.classes_]
        self.tfidf_weight = float(self.metadata.get("tfidf_weight", 0.5))
        self.temperature = float(self.metadata.get("temperature", 1.0))
        self.max_length = int(self.metadata.get("max_length", 128))
        self.pooling = str(self.metadata.get("pooling", "mean"))
        self.muril_model_name = str(self.metadata.get("muril_model", DEFAULT_METADATA["muril_model"]))
        self.abstain_threshold = float(self.metadata.get("abstain_threshold", 0.45))
        self.abstain_margin = float(self.metadata.get("abstain_margin", 0.10))

        declared = self.metadata.get("classes")
        if declared and list(declared) != self.classes:
            log.info(
                "[PredictionAgent][WARNING] metadata.json class order differs from "
                f"label_encoder.classes_ ({declared} vs {self.classes}); using the encoder."
            )

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = None
        self.model = None
        log.info(
            f"[PredictionAgent] Ready: MurIL={self.muril_model_name}, "
            f"max_length={self.max_length}, weight={self.tfidf_weight}, T={self.temperature}"
        )

    # -------------------------------------------------------------- metadata
    def _load_metadata(self) -> Dict[str, Any]:
        path = os.path.join(self.model_dir, "metadata.json")
        if not os.path.exists(path):
            log.info(
                "[PredictionAgent][WARNING] models/metadata.json is missing; "
                "falling back to defaults. Retrain to regenerate the bundle."
            )
            return dict(DEFAULT_METADATA)
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            merged = dict(DEFAULT_METADATA)
            merged.update({k: v for k, v in data.items() if v is not None})
            return merged
        except Exception as exc:  # pragma: no cover - corrupt metadata
            log.info(f"[PredictionAgent][WARNING] Could not read metadata.json ({exc}); using defaults.")
            return dict(DEFAULT_METADATA)

    # ---------------------------------------------------------------- model
    @property
    def muril_loaded(self) -> bool:
        return self.model is not None

    def load_muril(self) -> None:
        """Load the encoder on demand (TF-IDF-only questions never need it)."""
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        log.info(f"[PredictionAgent] Loading MuRIL: {self.muril_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.muril_model_name)
        self.model = AutoModel.from_pretrained(self.muril_model_name)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------- features
    def clean(self, text: object) -> str:
        """Shared cleaner: NFC + Kannada check (see ``agents.text_utils``)."""
        return text_utils.clean(text)

    def _embed(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        self.load_muril()
        assert self.model is not None and self.tokenizer is not None

        if not texts:
            return np.zeros((0, int(self.model.config.hidden_size)), dtype=np.float32)

        chunks: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state

            if self.pooling == "cls":
                pooled = hidden[:, 0, :]
            else:
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
            del encoded, hidden, pooled

        return np.vstack(chunks)

    def _predict_proba(self, cleaned_texts: List[str]) -> np.ndarray:
        """Calibrated ensemble probabilities for already-validated texts."""
        if not cleaned_texts:
            return np.zeros((0, len(self.classes)), dtype=np.float64)

        target = np.arange(len(self.classes))
        proba_tfidf = align_probabilities(
            self.model_tfidf.predict_proba(self.tfidf_vectorizer.transform(cleaned_texts)),
            self.model_tfidf.classes_,
            target,
        )
        proba_muril = align_probabilities(
            self.model_muril.predict_proba(self._embed(cleaned_texts)),
            self.model_muril.classes_,
            target,
        )
        blended = self.tfidf_weight * proba_tfidf + (1.0 - self.tfidf_weight) * proba_muril
        return apply_temperature(blended, self.temperature)

    # ------------------------------------------------------------- inference
    def predict_texts(self, texts: Sequence[object]) -> List[Dict[str, Any]]:
        """
        Predict one label per input.

        Each result has ``text``, ``cleaned``, ``sentiment`` (``None`` when
        unreadable), ``confidence`` (0–100), ``probabilities`` (0–100 per label),
        ``status`` and ``is_uncertain``.
        """
        texts = list(texts)
        if not texts:
            return []

        cleaned = [self.clean(t) for t in texts]
        reasons = [text_utils.reject_reason(t) for t in texts]
        results: List[Dict[str, Any]] = []
        for original, cleaned_text, reason in zip(texts, cleaned, reasons):
            results.append(
                {
                    "text": original,
                    "cleaned": cleaned_text,
                    "sentiment": None,
                    "confidence": 0.0,
                    "probabilities": {},
                    "status": "ok" if cleaned_text else reason,
                    "is_uncertain": False,
                }
            )

        valid_positions = [i for i, c in enumerate(cleaned) if c]
        if not valid_positions:
            log.info("[PredictionAgent] No readable Kannada text in the input; nothing to predict.")
            return results

        proba = self._predict_proba([cleaned[i] for i in valid_positions])

        for row, position in enumerate(valid_positions):
            p = proba[row]
            order = np.argsort(p)[::-1]
            top, second = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
            margin = float(p[top] - p[second])
            uncertain = p[top] < self.abstain_threshold or margin < self.abstain_margin

            results[position].update(
                {
                    "sentiment": self.classes[top],
                    "confidence": round(float(p[top] * 100.0), 2),
                    "probabilities": {
                        label: round(float(value * 100.0), 2)
                        for label, value in zip(self.classes, p)
                    },
                    "status": "uncertain" if uncertain else "ok",
                    "is_uncertain": bool(uncertain),
                }
            )

        return results

    # ---------------------------------------------------------- explanations
    def explain_text(self, text: object, max_words: int = 32, top_k: int = 8) -> Dict[str, Any]:
        """
        Occlusion-based word attributions for a single input.

        Each word is replaced by a neutral Kannada letter and the input is
        re-scored; the drop in the predicted class probability is that word's
        contribution. Positive values support the prediction, negative values
        contradict it. Slow by construction (one batched re-score per input) but
        it is exact, model-agnostic and trivial to defend in a viva.
        """
        cleaned = self.clean(text)
        if not cleaned:
            return {"text": text, "cleaned": "", "words": [], "sentiment": None, "confidence": 0.0}

        base = self.predict_texts([cleaned])[0]
        if base["sentiment"] is None:
            return {"text": text, "cleaned": cleaned, "words": [], **base}

        predicted_index = self.classes.index(base["sentiment"])
        words = text_utils.word_tokens(cleaned)
        if len(words) > max_words:
            # Keep the head and tail; that is where emotion cues usually sit.
            words = words[: max_words // 2] + words[-max_words // 2 :]

        variants = [" ".join(w if j != i else text_utils.MASK_TOKEN for j, w in enumerate(words)) for i in range(len(words))]
        if not variants:
            return {"text": text, "cleaned": cleaned, "words": [], **base}

        base_proba = base["confidence"] / 100.0
        variant_proba = self._predict_proba(variants)[:, predicted_index]

        contributions = []
        for word, value in zip(words, variant_proba):
            delta = float(base_proba - float(value))
            contributions.append(
                {
                    "word": word,
                    "delta": round(delta, 4),
                    "supports": bool(delta > 0),
                }
            )
        # Keep the original word order for display; rank only the top-k summary.
        ordered = list(contributions)
        ranked = sorted(contributions, key=lambda item: abs(item["delta"]), reverse=True)

        return {
            "text": text,
            "cleaned": cleaned,
            "sentiment": base["sentiment"],
            "confidence": base["confidence"],
            "status": base["status"],
            "is_uncertain": base["is_uncertain"],
            "words": ranked[:top_k],
            "all_words": ordered,
        }

    # --------------------------------------------------------------- export
    def save_to_excel(self, results: List[Dict[str, Any]], path: str = "artifacts/predictions.xlsx") -> None:
        """Write results to Excel, one flat row per input (no dict columns)."""
        import pandas as pd

        if not results:
            log.info("[PredictionAgent] No results to save.")
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        pd.DataFrame(self.to_rows(results)).to_excel(path, index=False)
        log.info(f"[PredictionAgent] Predictions saved to: {path}")

    @staticmethod
    def to_rows(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten results for tabular export (one column per class probability)."""
        classes = sorted({label for result in results for label in (result.get("probabilities") or {})})
        rows = []
        for result in results:
            row = {
                "text": result.get("text"),
                "cleaned": result.get("cleaned"),
                "sentiment": result.get("sentiment"),
                "confidence": result.get("confidence"),
                "status": result.get("status"),
            }
            for label in classes:
                row[f"p_{label}"] = (result.get("probabilities") or {}).get(label)
            rows.append(row)
        return rows
