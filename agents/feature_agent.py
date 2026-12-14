"""
Feature extraction: character TF-IDF and MuRIL embeddings.

Changes over the previous version (audited):

* ``max_length`` raised from 64 to 128 — 76% of the corpus exceeded 64 tokens,
  so a fifth of every document was being thrown away;
* mean pooling over the attention mask with L2 normalisation instead of an
  un-fine-tuned ``[CLS]`` vector;
* embeddings are cached to ``.npy`` keyed by model + max_length + pooling +
  corpus hash, so retraining does not re-run thousands of forward passes;
* MuRIL is loaded lazily, so the TF-IDF-only path (and the tests) never need
  torch or a 1.1 GB download;
* ``torch_dtype=`` (removed in transformers v5, kept only as a shim) is gone.
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Optional

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.logging_utils import log

DEFAULT_MURIL_MODEL = "google/muril-base-cased"
DEFAULT_MAX_LENGTH = 128
DEFAULT_POOLING = "mean"


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


class FeatureAgent:
    """Builds the two feature views used by the hybrid model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MURIL_MODEL,
        max_features: int = 20000,
        max_length: int = DEFAULT_MAX_LENGTH,
        pooling: str = DEFAULT_POOLING,
        cache_dir: str = "artifacts/cache",
        batch_size: int = 8,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.max_features = max_features
        self.max_length = max_length
        self.pooling = pooling
        self.cache_dir = cache_dir
        self.batch_size = batch_size

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        log.info(f"[FeatureAgent] Using device: {self.device}")

        # Loaded on demand — see _ensure_muril().
        self.tokenizer = None
        self.model = None

        log.info(
            f"[FeatureAgent] Initializing TfidfVectorizer(max_features={max_features}, "
            "analyzer=char_wb, ngram_range=(2, 4), sublinear_tf=True)"
        )
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=2,
        )

    # ------------------------------------------------------------- TF-IDF
    def fit_transform_tfidf(self, texts: List[str]):
        """Fit the character TF-IDF vectorizer and transform the training texts."""
        if not texts:
            raise ValueError("[FeatureAgent] No texts provided to fit_transform_tfidf().")
        log.info(f"[FeatureAgent] Fitting TF-IDF on {len(texts)} texts")
        features = self.vectorizer.fit_transform(texts)
        log.info(f"[FeatureAgent] TF-IDF matrix shape: {features.shape}")
        return features

    def transform_tfidf(self, texts: List[str]):
        """Transform texts with the already-fitted TF-IDF vectorizer."""
        if not texts:
            raise ValueError("[FeatureAgent] No texts provided to transform_tfidf().")
        return self.vectorizer.transform(texts)

    # -------------------------------------------------------------- MuRIL
    def _ensure_muril(self) -> None:
        """Load the tokenizer and encoder the first time they are needed."""
        if self.model is not None and self.tokenizer is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        log.info(f"[FeatureAgent] Loading tokenizer and model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    @property
    def hidden_size(self) -> int:
        self._ensure_muril()
        assert self.model is not None
        return int(self.model.config.hidden_size)

    def _cache_path(self, texts: List[str], pooling: str) -> str:
        digest = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:12]
        signature = f"{self.model_name}|{self.max_length}|{pooling}|{digest}"
        key = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"muril_{key}.npy")

    def extract_muril_embeddings(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        max_length: Optional[int] = None,
        use_cache: bool = True,
        pooling: Optional[str] = None,
    ) -> np.ndarray:
        """
        L2-normalised MuRIL embeddings of shape ``(n, 768)``.

        ``pooling`` is ``"mean"`` (masked average, the default) or ``"cls"``.
        The orchestrator measures both on the validation split and keeps the
        better one, because which pooling wins is an empirical question for a
        frozen encoder.

        Results are cached on disk keyed by model + max_length + pooling +
        corpus hash; a cache file is only used when its row count matches.
        """
        pooling = pooling or self.pooling

        if not texts:
            return np.zeros((0, self.hidden_size), dtype=np.float32)

        # Check the cache *before* loading a 1.1 GB checkpoint.
        cache_file = self._cache_path(texts, pooling) if use_cache else None
        if cache_file and os.path.exists(cache_file):
            cached = np.load(cache_file)
            if cached.shape[0] == len(texts):
                log.info(f"[FeatureAgent] Loaded cached MuRIL embeddings ({pooling}): {cache_file}")
                return cached

        self._ensure_muril()
        assert self.model is not None and self.tokenizer is not None

        batch_size = batch_size or self.batch_size
        max_length = max_length or self.max_length

        log.info(
            f"[FeatureAgent] Extracting MuRIL embeddings for {len(texts)} texts "
            f"(batch_size={batch_size}, max_length={max_length}, pooling={pooling})"
        )
        chunks: List[np.ndarray] = []
        num_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            batch_texts = texts[start : start + batch_size]
            if batch_idx == 0 or (batch_idx + 1) % 10 == 0:
                log.info(f"[FeatureAgent] Batch {batch_idx + 1}/{num_batches}")

            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state

            if pooling == "cls":
                pooled = hidden[:, 0, :]
            else:
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
            del encoded, hidden, pooled

        embeddings = np.vstack(chunks)
        log.info(f"[FeatureAgent] Embeddings ready ({pooling}); shape={embeddings.shape}")

        if cache_file:
            os.makedirs(self.cache_dir, exist_ok=True)
            np.save(cache_file, embeddings)
            log.info(f"[FeatureAgent] Embeddings cached to: {cache_file}")

        return embeddings

    def describe(self) -> dict:
        """Feature configuration, written into ``models/metadata.json``."""
        return {
            "muril_model": self.model_name,
            "max_length": int(self.max_length),
            "pooling": self.pooling,
            "tfidf": {
                "analyzer": "char_wb",
                "ngram_range": [2, 4],
                "sublinear_tf": True,
                "min_df": 2,
                "max_features": int(self.max_features),
            },
        }
