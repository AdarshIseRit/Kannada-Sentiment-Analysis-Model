"""
Data loading and cleaning for the Kannada emotion corpus.

Changes over the previous version (all audited):

* cleaning is delegated to :mod:`agents.text_utils` — one definition shared with
  inference, NFC-normalised, and it no longer deletes Latin characters;
* exact duplicate rows are removed *before* the train/test split (the old
  pipeline leaked 19 duplicates into the test set);
* Excel, CSV and JSONL are all accepted, and ``dataset.csv`` is written next to
  the Excel file so the corpus is diffable;
* every cleaning decision is recorded in ``self.stats`` so ``metrics.json`` can
  report what actually happened to the data.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agents import text_utils
from agents.logging_utils import log

SUPPORTED_SUFFIXES = (".xlsx", ".xlsm", ".xls", ".csv", ".jsonl", ".json")


class DataAgent:
    """
    Load, validate, clean and deduplicate the Kannada emotion dataset.

    The dataset must contain a text column (default ``kannada_text``) and a
    label column (default ``sentiment``).
    """

    def __init__(
        self,
        file_path: str,
        text_col: str = "kannada_text",
        label_col: str = "sentiment",
        min_chars: int = text_utils.MIN_CHARS,
        min_class_samples: int = 2,
        deduplicate: bool = True,
        export_csv: bool = True,
    ) -> None:
        self.file_path: str = file_path
        self.text_col: str = text_col
        self.label_col: str = label_col
        self.min_chars: int = min_chars
        self.min_class_samples: int = min_class_samples
        self.deduplicate: bool = deduplicate
        self.export_csv: bool = export_csv
        self._clean_df: Optional[pd.DataFrame] = None
        self.stats: Dict[str, Any] = {}

    # ------------------------------------------------------------------ io
    def _read(self) -> pd.DataFrame:
        suffix = os.path.splitext(self.file_path)[1].lower()
        if suffix in (".xlsx", ".xlsm", ".xls"):
            return pd.read_excel(self.file_path)
        if suffix == ".csv":
            return pd.read_csv(self.file_path)
        if suffix in (".jsonl", ".json"):
            return pd.read_json(self.file_path, lines=suffix == ".jsonl")
        raise ValueError(
            f"[DataAgent] Unsupported dataset format '{suffix}'. "
            f"Expected one of {', '.join(SUPPORTED_SUFFIXES)}."
        )

    def load_and_clean(self) -> pd.DataFrame:
        """Load the dataset and apply every cleaning step, recording statistics."""
        log.info("[DataAgent] Starting load_and_clean()")

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Dataset file not found at path: {self.file_path}")

        log.info(f"[DataAgent] Reading dataset: {self.file_path}")
        df = self._read()
        if df.empty:
            raise ValueError("Loaded dataset is empty.")

        rows_raw = int(len(df))
        log.info(f"[DataAgent] Initial dataset shape: {df.shape}")

        missing_cols = [
            col for col in (self.text_col, self.label_col) if col not in df.columns
        ]
        if missing_cols:
            raise ValueError(f"Required columns missing from dataset: {missing_cols}")

        # Preserve any extra columns (metadata) but never let them interfere.
        df = df[[c for c in df.columns]].copy()

        df = df.dropna(subset=[self.text_col, self.label_col])
        rows_after_nulls = int(len(df))
        df[self.label_col] = df[self.label_col].astype(str).str.strip().str.lower()

        # Text cleaning: NFC + allowed characters + Kannada-presence check.
        # Record why a row was rejected *before* the original text is replaced.
        reasons: Dict[str, int] = {}
        cleaned_values: List[str] = []
        for original in df[self.text_col]:
            cleaned_value = text_utils.clean(original, min_chars=self.min_chars)
            if not cleaned_value:
                reason = text_utils.reject_reason(original)
                reasons[reason] = reasons.get(reason, 0) + 1
            cleaned_values.append(cleaned_value)
        df[self.text_col] = cleaned_values

        empty_mask = df[self.text_col].str.len() == 0
        rows_rejected_text = int(empty_mask.sum())
        if rows_rejected_text:
            log.info(f"[DataAgent] Removed {rows_rejected_text} unusable rows: {reasons}")
        df = df[~empty_mask]

        duplicates_removed = 0
        if self.deduplicate:
            before = len(df)
            df = df.drop_duplicates(subset=[self.text_col], keep="first")
            duplicates_removed = int(before - len(df))
            log.info(f"[DataAgent] Removed {duplicates_removed} exact duplicate rows")

        if df.empty:
            raise ValueError("All rows were removed during cleaning; dataset is empty.")

        label_counts = df[self.label_col].value_counts()
        valid_labels = label_counts[label_counts >= self.min_class_samples].index
        dropped_labels = {
            str(label): int(count)
            for label, count in label_counts[label_counts < self.min_class_samples].items()
        }
        if dropped_labels:
            log.info(f"[DataAgent] Dropped rare labels (<{self.min_class_samples}): {dropped_labels}")
        df = df[df[self.label_col].isin(valid_labels)]

        if df.empty:
            raise ValueError("All rows were removed after filtering rare labels.")

        df = df.reset_index(drop=True)
        self._clean_df = df

        counts = {str(k): int(v) for k, v in df[self.label_col].value_counts().items()}
        lengths = df[self.text_col].str.len()
        self.stats = {
            "path": os.path.basename(self.file_path),
            "rows_raw": rows_raw,
            "rows_after_null_drop": rows_after_nulls,
            "rows_missing_values": rows_raw - rows_after_nulls,
            "rows_rejected_text": rows_rejected_text,
            "rejection_reasons": reasons,
            "duplicates_removed": duplicates_removed,
            "rows_used": int(len(df)),
            "class_counts": counts,
            "dropped_labels": dropped_labels,
            "dataset_hash": self.dataset_hash(df),
            "mean_chars": round(float(lengths.mean()), 1),
            "median_chars": int(lengths.median()),
            "mean_words": round(
                float(df[self.text_col].str.split().str.len().mean()), 1
            ),
            "code_mixed_rows": int(
                df[self.text_col].astype(str).apply(text_utils.is_code_mixed).sum()
            ),
        }

        log.info("[DataAgent] Class distribution after cleaning:")
        log.info(df[self.label_col].value_counts().to_string())
        log.info(f"[DataAgent] {len(df)} usable rows (from {rows_raw} raw)")

        if self.export_csv and os.path.splitext(self.file_path)[1].lower() != ".csv":
            csv_path = os.path.splitext(self.file_path)[0] + ".csv"
            df[[self.text_col, self.label_col]].to_csv(csv_path, index=False, encoding="utf-8")
            log.info(f"[DataAgent] CSV copy written to: {csv_path}")

        return self._clean_df

    @staticmethod
    def dataset_hash(df: pd.DataFrame, text_col: str = "kannada_text") -> str:
        """Order-independent hash of the cleaned corpus, for metadata/provenance."""
        joined = "\n".join(sorted(df[text_col].astype(str).tolist()))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]

    # -------------------------------------------------------------- access
    def get_texts_and_labels(self) -> Tuple[List[str], List[str]]:
        """Return cleaned texts and labels, loading on first use."""
        if self._clean_df is None:
            self.load_and_clean()

        assert self._clean_df is not None  # for type checkers
        texts = self._clean_df[self.text_col].astype(str).tolist()
        labels = self._clean_df[self.label_col].astype(str).tolist()
        if not texts or not labels:
            raise ValueError("Cleaned dataset has no texts or labels.")
        return texts, labels

    def get_dataframe(self) -> pd.DataFrame:
        """Return the cleaned DataFrame, loading on first use."""
        if self._clean_df is None:
            self.load_and_clean()
        assert self._clean_df is not None
        return self._clean_df
