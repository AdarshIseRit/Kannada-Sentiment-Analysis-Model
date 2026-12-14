"""
Model training and artifact saving.

Changes over the previous version (audited):

* ``class_weight="balanced"`` removed from the default configuration. The classes
  are within 391–427 samples of each other, so balancing bought nothing and
  deliberately distorted the class priors, which in turn made the displayed
  confidence uncalibrated. It stays available as an option.
* a ``models/metadata.json`` bundle is written next to the pickles, recording the
  MuRIL checkpoint, ``max_length``, pooling, ensemble weight, temperature, label
  order, dataset hash, git SHA and the metrics achieved. Inference reads it
  instead of hardcoding ``google/muril-base-cased`` and ``0.35/0.65``.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from agents.logging_utils import log

METADATA_FILENAME = "metadata.json"
SCHEMA_VERSION = 2


def git_sha(default: str = "unknown") -> str:
    """Short SHA of HEAD, or ``default`` outside a git checkout."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or default
    except Exception:
        return default


class TrainingAgent:
    """Trains the two logistic-regression heads and persists the bundle."""

    def __init__(
        self,
        model_save_dir: str = "models",
        C: float = 10.0,
        class_weight: Optional[str] = None,
        max_iter: int = 3000,
        random_state: int = 42,
    ) -> None:
        self.model_save_dir = model_save_dir
        os.makedirs(self.model_save_dir, exist_ok=True)
        log.info(f"[TrainingAgent] Models will be saved to: {self.model_save_dir}")

        self.C = C
        self.C_tfidf = C
        self.C_muril = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state

        self.model_tfidf = self.make_head(C)
        self.model_muril = self.make_head(C)
        self.label_encoder = LabelEncoder()

    def make_head(self, C: float) -> LogisticRegression:
        """A fresh classifier with the configured solver/weighting and a given C."""
        return LogisticRegression(
            C=C,
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver="lbfgs",
            class_weight=self.class_weight,
        )

    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """Fit the label encoder and return encoded training labels."""
        if not labels:
            raise ValueError("[TrainingAgent] No labels provided to encode_labels().")
        encoded = self.label_encoder.fit_transform(labels)
        mapping = dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))
        log.info(f"[TrainingAgent] Label mapping: {mapping}")
        return encoded

    def train(
        self,
        tfidf_features,
        muril_embeddings: np.ndarray,
        encoded_labels: np.ndarray,
    ) -> None:
        """Fit both classifiers on the training split."""
        n = tfidf_features.shape[0]
        if n != muril_embeddings.shape[0] or n != encoded_labels.shape[0]:
            raise ValueError(
                "[TrainingAgent] Mismatched number of samples between TF-IDF, "
                "MuRIL and labels."
            )

        log.info(f"[TrainingAgent] Training TF-IDF classifier on {n} samples")
        self.model_tfidf.fit(tfidf_features, encoded_labels)

        log.info(f"[TrainingAgent] Training MuRIL classifier on {n} samples")
        self.model_muril.fit(muril_embeddings, encoded_labels)

    # ---------------------------------------------------------------- save
    def save(self, feature_agent, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Write the four pickles plus ``metadata.json``.

        Returns the metadata path.
        """
        os.makedirs(self.model_save_dir, exist_ok=True)

        artifact_map = {
            "model_tfidf.pkl": self.model_tfidf,
            "model_muril.pkl": self.model_muril,
            "tfidf_vectorizer.pkl": feature_agent.vectorizer,
            "label_encoder.pkl": self.label_encoder,
        }
        for filename, obj in artifact_map.items():
            path = os.path.join(self.model_save_dir, filename)
            joblib.dump(obj, path)
            log.info(f"[TrainingAgent] Saved {filename} ({os.path.getsize(path) / 1024:.0f} KB)")

        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "classes": [str(c) for c in self.label_encoder.classes_],
            "training": {
                "C": self.C,
                "C_tfidf": self.C_tfidf,
                "C_muril": self.C_muril,
                "class_weight": self.class_weight,
                "solver": "lbfgs",
                "random_state": self.random_state,
            },
        }
        payload.update(feature_agent.describe())
        if metadata:
            payload.update(metadata)

        meta_path = os.path.join(self.model_save_dir, METADATA_FILENAME)
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        log.info(f"[TrainingAgent] Saved bundle metadata to: {meta_path}")
        return meta_path
