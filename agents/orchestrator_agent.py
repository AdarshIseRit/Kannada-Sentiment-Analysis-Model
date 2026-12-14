"""
End-to-end orchestration of training, tuning and evaluation.

The pipeline is deliberately split three ways so that *nothing* reported on the
test set has been tuned on it:

    train (70%)  -> fit TF-IDF and both classifiers
    val   (10%)  -> tune the ensemble weight, fit the calibration temperature
    test  (20%)  -> scored exactly once, and only those numbers are reported

Other audited fixes: duplicates are removed by ``DataAgent`` before splitting;
cross-validation uses ``StratifiedKFold`` and is skipped (with a warning) when a
class is too small to support it; every metric is written to
``artifacts/metrics.json`` and the tuned values are stored in
``models/metadata.json`` so inference can never disagree with training.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from agents import text_utils
from agents.data_agent import DataAgent
from agents.evaluation_agent import EvaluationAgent, align_probabilities
from agents.feature_agent import FeatureAgent
from agents.logging_utils import log
from agents.prediction_agent import PredictionAgent
from agents.training_agent import TrainingAgent, git_sha

TEST_SPLIT_FILENAME = "test_split.jsonl"


def set_seed(seed: int = 42) -> None:
    """Seed numpy and torch (when available) for reproducible runs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        pass


class OrchestratorAgent:
    """Coordinates the data, feature, training and evaluation agents."""

    def __init__(
        self,
        data_path: str,
        model_dir: str = "models",
        output_dir: str = "artifacts",
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        max_length: int = 128,
        muril_model: str = "google/muril-base-cased",
        feature_agent: Optional[FeatureAgent] = None,
        training_agent: Optional[TrainingAgent] = None,
        evaluation_agent: Optional[EvaluationAgent] = None,
        data_agent: Optional[DataAgent] = None,
    ) -> None:
        self.data_path = data_path
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

        self.data_agent = data_agent or DataAgent(file_path=data_path)
        self.feature_agent = feature_agent or FeatureAgent(
            model_name=muril_model,
            max_length=max_length,
            cache_dir=os.path.join(output_dir, "cache"),
        )
        self.training_agent = training_agent or TrainingAgent(model_save_dir=model_dir)
        self.evaluation_agent = evaluation_agent or EvaluationAgent(output_dir=output_dir)

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

    # ---------------------------------------------------------------- split
    def _split(
        self, texts: List[str], labels: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        """Stratified train/val/test split computed on indices."""
        indices = np.arange(len(texts))
        labels_arr = np.asarray(labels)
        _, counts = np.unique(labels_arr, return_counts=True)

        min_count = int(counts.min()) if counts.size else 0
        effective_val = self.val_size
        if min_count < 5 or len(texts) < 40:
            log.info(
                "[OrchestratorAgent] Dataset is too small for a separate validation split; "
                "using fixed defaults for blend weight and temperature."
            )
            effective_val = 0.0

        stratify = labels_arr if min_count >= 4 and counts.size > 1 else None
        try:
            trainval_idx, test_idx = train_test_split(
                indices,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify,
            )
        except ValueError as exc:
            log.info(f"[OrchestratorAgent] Stratified test split failed ({exc}); falling back.")
            trainval_idx, test_idx = train_test_split(
                indices, test_size=self.test_size, random_state=self.random_state
            )

        if effective_val <= 0.0:
            return trainval_idx, np.array([], dtype=int), None, test_idx, labels_arr, np.asarray(texts)

        relative_val = effective_val / (1.0 - self.test_size)
        stratify_trainval = labels_arr[trainval_idx] if stratify is not None else None
        try:
            train_idx, val_idx = train_test_split(
                trainval_idx,
                test_size=relative_val,
                random_state=self.random_state,
                stratify=stratify_trainval,
            )
        except ValueError as exc:
            log.info(f"[OrchestratorAgent] Validation split failed ({exc}); skipping validation.")
            return trainval_idx, np.array([], dtype=int), None, test_idx, labels_arr, np.asarray(texts)

        return train_idx, val_idx, None, test_idx, labels_arr, np.asarray(texts)

    @staticmethod
    def _subset(values, indices):
        return [values[i] for i in indices]

    # ------------------------------------------------------------- pipeline
    def run_training_pipeline(self) -> Dict[str, Any]:
        """Run the full pipeline and return the metrics dictionary."""
        start = time.time()
        set_seed(self.random_state)
        log.info("[OrchestratorAgent] Starting training pipeline")

        texts, labels = self.data_agent.get_texts_and_labels()
        log.info(f"[OrchestratorAgent] Loaded {len(texts)} labelled rows")

        train_idx, val_idx, _, test_idx, labels_arr, texts_arr = self._split(texts, labels)
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        test_texts = [texts[i] for i in test_idx]
        test_labels = [labels[i] for i in test_idx]

        log.info(
            f"[OrchestratorAgent] Split -> train={len(train_texts)} "
            f"val={len(val_texts)} test={len(test_texts)}"
        )

        # ---- features
        tfidf_train = self.feature_agent.fit_transform_tfidf(train_texts)
        tfidf_val = self.feature_agent.transform_tfidf(val_texts) if val_texts else None
        tfidf_test = self.feature_agent.transform_tfidf(test_texts)

        y_train = self.training_agent.encode_labels(train_labels)
        classes = [str(c) for c in self.training_agent.label_encoder.classes_]
        y_val = (
            self.training_agent.label_encoder.transform(val_labels) if val_labels else np.array([], dtype=int)
        )
        y_test = self.training_agent.label_encoder.transform(test_labels)

        # ---- choose the MuRIL pooling on validation, by measurement
        # Frozen-encoder pooling is an empirical question: mean pooling averages
        # away a short emotion cue in a long document, while [CLS] from an
        # un-fine-tuned model is noisy. Rather than assume, probe both.
        candidates = ["mean", "cls"]
        variants: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]] = {}
        pooling_report: List[Dict[str, Any]] = []
        for pooling in candidates:
            muril_tr = self.feature_agent.extract_muril_embeddings(train_texts, pooling=pooling)
            muril_va = (
                self.feature_agent.extract_muril_embeddings(val_texts, pooling=pooling)
                if val_texts
                else None
            )
            val_accuracy: Optional[float] = None
            if muril_va is not None:
                probe = LogisticRegression(
                    C=self.training_agent.C,
                    max_iter=3000,
                    random_state=self.random_state,
                    solver="lbfgs",
                )
                probe.fit(muril_tr, y_train)
                val_accuracy = round(float(probe.score(muril_va, y_val)), 4)
            variants[pooling] = (muril_tr, muril_va, val_accuracy)
            pooling_report.append({"pooling": pooling, "val_accuracy": val_accuracy})
            log.info(f"[OrchestratorAgent] MuRIL pooling '{pooling}' validation accuracy: {val_accuracy}")

        if val_texts and any(v[2] is not None for v in variants.values()):
            best_pooling = max(candidates, key=lambda p: variants[p][2] or -1.0)
        else:
            best_pooling = "mean"
        self.feature_agent.pooling = best_pooling
        log.info(f"[OrchestratorAgent] Selected MuRIL pooling: {best_pooling}")

        muril_train, muril_val, _ = variants[best_pooling]
        muril_test = self.feature_agent.extract_muril_embeddings(test_texts, pooling=best_pooling)

        # ---- tune regularisation and the blend on out-of-fold predictions
        # Both heads previously shared a hardcoded C=10, and the blend weight was
        # tuned on a 242-row validation slice — noisy enough to swing between 0.25
        # and 0.75 across reruns. Out-of-fold predictions over the whole training
        # split are far more stable; validation is then used only for calibration.
        n_classes = len(classes)
        target = np.arange(n_classes)
        c_grid = [0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0]
        _, train_counts = np.unique(y_train, return_counts=True)
        n_splits = int(min(5, train_counts.min())) if train_counts.size else 0

        c_report: Dict[str, Any] = {}
        oof_probas: Dict[str, np.ndarray] = {}
        folds = []
        if n_splits >= 2:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            folds = list(splitter.split(np.zeros(len(y_train)), y_train))

        validation_features = {"tfidf": tfidf_val, "muril": muril_val}

        for name, features in (("tfidf", tfidf_train), ("muril", muril_train)):
            table: Dict[str, Any] = {}
            best_c, best_mean, best_oof = self.training_agent.C, -1.0, None

            for candidate in c_grid:
                if folds:
                    oof = np.zeros((len(y_train), n_classes))
                    fold_scores = []
                    for fit_idx, eval_idx in folds:
                        head = self.training_agent.make_head(candidate)
                        head.fit(features[fit_idx], y_train[fit_idx])
                        proba = align_probabilities(
                            head.predict_proba(features[eval_idx]), head.classes_, target
                        )
                        oof[eval_idx] = proba
                        fold_scores.append(float((proba.argmax(axis=1) == y_train[eval_idx]).mean()))
                    mean = float(np.mean(fold_scores))
                    table[str(candidate)] = {
                        "cv_accuracy": round(mean, 4),
                        "cv_std": round(float(np.std(fold_scores)), 4),
                    }
                    if mean > best_mean + 1e-9:
                        best_c, best_mean, best_oof = candidate, mean, oof
                elif validation_features[name] is not None:
                    head = self.training_agent.make_head(candidate)
                    head.fit(features, y_train)
                    score = round(float(head.score(validation_features[name], y_val)), 4)
                    table[str(candidate)] = {"val_accuracy": score}
                    if score > best_mean:
                        best_c, best_mean = candidate, score
                else:
                    table["skipped"] = "no validation data for model selection"
                    break

            if name == "tfidf":
                self.training_agent.C_tfidf = best_c
                self.training_agent.model_tfidf = self.training_agent.make_head(best_c)
            else:
                self.training_agent.C_muril = best_c
                self.training_agent.model_muril = self.training_agent.make_head(best_c)
            c_report[name] = {"selected": best_c, "by_C": table}
            if best_oof is not None:
                oof_probas[name] = best_oof
            log.info(f"[OrchestratorAgent] {name} head C selected by out-of-fold CV: {best_c}")

        # ---- training on the full training split
        self.training_agent.train(tfidf_train, muril_train, y_train)

        # ---- blend weight (out-of-fold) and calibration (validation)
        tfidf_weight, weight_curve = 0.5, []
        temperature = 1.0
        weight_source = "default"
        if {"tfidf", "muril"} <= set(oof_probas):
            tfidf_weight, weight_curve = self.evaluation_agent.tune_weight(
                oof_probas["tfidf"], oof_probas["muril"], y_train
            )
            weight_source = "out_of_fold_train"

        if val_texts:
            proba_val_tfidf = align_probabilities(
                self.training_agent.model_tfidf.predict_proba(tfidf_val),
                self.training_agent.model_tfidf.classes_,
                target,
            )
            proba_val_muril = align_probabilities(
                self.training_agent.model_muril.predict_proba(muril_val),
                self.training_agent.model_muril.classes_,
                target,
            )
            if weight_source == "default":
                tfidf_weight, weight_curve = self.evaluation_agent.tune_weight(
                    proba_val_tfidf, proba_val_muril, y_val
                )
                weight_source = "validation"
            val_blend = self.evaluation_agent.blend(proba_val_tfidf, proba_val_muril, tfidf_weight)
            temperature = self.evaluation_agent.fit_temperature(val_blend, y_val)
            log.info(f"[OrchestratorAgent] Calibration temperature fitted on validation: {temperature:.2f}")
        else:
            log.info("[OrchestratorAgent] No validation split; using temperature=1.00")

        # ---- evaluation on the untouched test set
        proba_test_tfidf = align_probabilities(
            self.training_agent.model_tfidf.predict_proba(tfidf_test),
            self.training_agent.model_tfidf.classes_,
            np.arange(len(classes)),
        )
        proba_test_muril = align_probabilities(
            self.training_agent.model_muril.predict_proba(muril_test),
            self.training_agent.model_muril.classes_,
            np.arange(len(classes)),
        )

        keyword_predictions = np.array(
            [classes.index(text_utils.keyword_predict(t)[0]) if text_utils.keyword_predict(t)[0] in classes else 0
             for t in test_texts]
        )
        extra_models = {"keyword": self.evaluation_agent.score(y_test, keyword_predictions)}

        metrics = self.evaluation_agent.evaluate(
            proba_tfidf=proba_test_tfidf,
            proba_muril=proba_test_muril,
            y_true=y_test,
            class_names=classes,
            tfidf_weight=tfidf_weight,
            temperature=temperature,
            extra_models=extra_models,
        )

        # ---- cross-validation on the training split only
        cv_results = self._cross_validate(tfidf_train, muril_train, y_train)

        # ---- persist split for downstream scripts (robustness benchmark)
        self._write_test_split(test_texts, test_labels)

        dataset_stats = dict(self.data_agent.stats)
        metrics = {
            "schema_version": 2,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            **metrics,
            "dataset": dataset_stats,
            "split": {
                "train": len(train_texts),
                "val": len(val_texts),
                "test": len(test_texts),
                "test_size": self.test_size,
                "val_size": self.val_size,
                "random_state": self.random_state,
            },
            "config": {
                **self.feature_agent.describe(),
                "tfidf_weight": round(float(tfidf_weight), 2),
                "temperature": round(float(temperature), 4),
                "logreg_C": self.training_agent.C,
                "logreg_C_tfidf": self.training_agent.C_tfidf,
                "logreg_C_muril": self.training_agent.C_muril,
                "weight_source": weight_source,
                "class_weight": self.training_agent.class_weight,
                "random_state": self.random_state,
            },
            "ensemble_weight_curve": weight_curve,
            "pooling_selection": pooling_report,
            "regularisation_selection": c_report,
            "cross_validation": cv_results,
        }

        self.evaluation_agent.write_metrics(metrics)
        self.evaluation_agent.write_leaderboard(metrics)

        metadata = {
            "tfidf_weight": round(float(tfidf_weight), 2),
            "temperature": round(float(temperature), 4),
            "abstain_threshold": 0.45,
            "abstain_margin": 0.10,
            "dataset": dataset_stats,
            "split": metrics["split"],
            "metrics": {
                "accuracy": metrics["models"]["ensemble"]["accuracy"],
                "macro_f1": metrics["models"]["ensemble"]["macro_f1"],
            },
        }
        self.training_agent.save(self.feature_agent, metadata=metadata)

        self.evaluation_agent.plot_model_comparison(metrics["models"])

        log.info(
            f"[OrchestratorAgent] Pipeline finished in {time.time() - start:.1f}s; "
            f"test accuracy={metrics['models']['ensemble']['accuracy']:.4f}"
        )
        return metrics

    # ------------------------------------------------------------------ cv
    def _cross_validate(self, tfidf_train, muril_train, y_train) -> Dict[str, Any]:
        _, counts = np.unique(y_train, return_counts=True)
        if counts.size < 2 or int(counts.min()) < 3:
            log.info("[OrchestratorAgent] Skipping cross-validation: a class has fewer than 3 samples.")
            return {"skipped": True, "reason": "class_too_small"}

        n_splits = int(min(5, counts.min()))
        if n_splits < 2:
            return {"skipped": True, "reason": "insufficient_classes"}
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        results: Dict[str, Any] = {"n_splits": n_splits}
        for name, model, features in (
            ("tfidf", self.training_agent.model_tfidf, tfidf_train),
            ("muril", self.training_agent.model_muril, muril_train),
        ):
            try:
                scores = cross_val_score(model, features, y_train, cv=splitter, scoring="accuracy")
                results[name] = {
                    "mean": round(float(scores.mean()), 4),
                    "std": round(float(scores.std()), 4),
                    "folds": [round(float(s), 4) for s in scores],
                }
                log.info(f"[OrchestratorAgent] {name} {n_splits}-fold CV: {scores.mean():.4f} ± {scores.std():.4f}")
            except Exception as exc:  # pragma: no cover - defensive
                log.info(f"[OrchestratorAgent] Cross-validation failed for {name}: {exc}")
                results[name] = {"error": str(exc)}
        return results

    # --------------------------------------------------------- test split io
    def _write_test_split(self, texts: List[str], labels: List[str]) -> None:
        path = os.path.join(self.output_dir, TEST_SPLIT_FILENAME)
        with open(path, "w", encoding="utf-8") as handle:
            for text, label in zip(texts, labels):
                handle.write(json.dumps({"text": text, "label": label}, ensure_ascii=False) + "\n")
        log.info(f"[OrchestratorAgent] Held-out test split saved to: {path}")

    # ------------------------------------------------------------ prediction
    def run_prediction_pipeline(self, texts: List[str]) -> List[Dict[str, object]]:
        """Load the saved bundle and predict."""
        predictor = PredictionAgent(model_dir=self.model_dir)
        return predictor.predict_texts(texts)
