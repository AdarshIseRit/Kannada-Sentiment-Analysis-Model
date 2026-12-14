"""
Evaluation: honest metrics, written once, read everywhere.

New in this version (all audited gaps):

* ``artifacts/metrics.json`` is the single machine-readable source of truth for
  accuracy, macro/weighted F1, per-class scores, bootstrap confidence intervals,
  cross-validation results, the tuned ensemble weight, calibration temperature,
  ECE before/after and McNemar significance;
* the ensemble weight is tuned on a validation split instead of being the literal
  ``0.35/0.65``;
* probabilities are calibrated with temperature scaling fitted on validation;
* the confusion matrix is also written row-normalised, and a reliability diagram
  plus a leaderboard are generated from the same numbers;
* nothing here invents a number: every value comes from the arrays passed in.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

from agents.logging_utils import log

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

METRICS_FILENAME = "metrics.json"


# --------------------------------------------------------------------- maths
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def align_probabilities(proba: np.ndarray, model_classes: Sequence, classes: Sequence) -> np.ndarray:
    """Reorder a probability matrix onto the canonical class order."""
    if list(model_classes) == list(classes):
        return proba
    index = {label: i for i, label in enumerate(model_classes)}
    out = np.zeros((proba.shape[0], len(classes)), dtype=np.float64)
    for j, label in enumerate(classes):
        if label in index:
            out[:, j] = proba[:, index[label]]
    return out


def accuracy_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> List[float]:
    """95% bootstrap percentile interval for accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return [0.0, 0.0]
    scores = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        scores[i] = accuracy_score(y_true[idx], y_pred[idx])
    return [round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)]


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Standard ECE: bins by confidence, weights the |accuracy - confidence| gap."""
    confidence = proba.max(axis=1)
    prediction = proba.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fit_temperature(proba: np.ndarray, y_true: np.ndarray) -> float:
    """
    One-parameter temperature scaling fitted by minimising validation NLL.

    Works on a probability matrix by converting to log-space, so it can be
    applied to the already-averaged ensemble output.
    """
    logits = np.log(np.clip(proba, 1e-12, 1.0))

    def nll(temperature: float) -> float:
        return float(log_loss(y_true, softmax(logits / temperature), labels=list(range(proba.shape[1]))))

    # The lower bound matters: a blend of two classifiers is often under-confident,
    # so the optimum can sit below 1. 0.5 was previously a boundary hit.
    grid = np.linspace(0.25, 5.0, 96)
    losses = [nll(t) for t in grid]
    return float(grid[int(np.argmin(losses))])


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    if temperature is None or abs(temperature - 1.0) < 1e-9:
        return proba
    return softmax(np.log(np.clip(proba, 1e-12, 1.0)) / temperature)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact binomial McNemar test between two classifiers on the same items."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n01 = int(np.sum(correct_a & ~correct_b))
    n10 = int(np.sum(~correct_a & correct_b))
    n = n01 + n10
    p_value = 1.0 if n == 0 else float(binomtest(n01, n, 0.5).pvalue)
    return {
        "n_a_only_correct": n01,
        "n_b_only_correct": n10,
        "n_discordant": n,
        "p_value": round(p_value, 6),
        "significant_at_0_05": bool(p_value < 0.05),
    }


# ------------------------------------------------------------------- agent
class EvaluationAgent:
    """Computes metrics, tunes the blend, calibrates, and writes artifacts."""

    def __init__(self, output_dir: str = "artifacts") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        log.info(f"[EvaluationAgent] Artifacts will be saved to: {self.output_dir}")

    # ------------------------------------------------------------ metrics
    @staticmethod
    def score(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "accuracy_ci95": accuracy_ci(y_true, y_pred),
            "n": int(len(y_true)),
        }

    @staticmethod
    def tune_weight(
        proba_tfidf: np.ndarray,
        proba_muril: np.ndarray,
        y_true: np.ndarray,
        grid: Optional[Sequence[float]] = None,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Grid-search the TF-IDF/MuRIL blend on a validation split."""
        grid = list(grid) if grid is not None else [round(w, 2) for w in np.arange(0.0, 1.0001, 0.05)]
        curve: List[Dict[str, float]] = []
        best_w, best_acc = 0.5, -1.0
        for weight in grid:
            blended = weight * proba_tfidf + (1.0 - weight) * proba_muril
            acc = float(accuracy_score(y_true, blended.argmax(axis=1)))
            macro = float(f1_score(y_true, blended.argmax(axis=1), average="macro", zero_division=0))
            curve.append({"tfidf_weight": round(weight, 2), "accuracy": round(acc, 4), "macro_f1": round(macro, 4)})
            # Tie-break towards the middle so a flat curve does not pick an extreme.
            if acc > best_acc + 1e-9 or (abs(acc - best_acc) <= 1e-9 and abs(weight - 0.5) < abs(best_w - 0.5)):
                best_w, best_acc = weight, acc
        log.info(f"[EvaluationAgent] Tuned TF-IDF weight over {len(y_true)} rows: {best_w:.2f} (accuracy {best_acc:.4f})")
        return float(best_w), curve

    @staticmethod
    def blend(proba_tfidf: np.ndarray, proba_muril: np.ndarray, weight: float) -> np.ndarray:
        return weight * proba_tfidf + (1.0 - weight) * proba_muril

    @staticmethod
    def fit_temperature(proba: np.ndarray, y_true: np.ndarray) -> float:
        """Temperature scaling fitted on validation probabilities."""
        return fit_temperature(proba, y_true)

    @staticmethod
    def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
        return apply_temperature(proba, temperature)

    # ------------------------------------------------------------ artifacts
    def _plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str],
        normalised: bool = False,
    ) -> str:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        if normalised:
            row_sums = cm.sum(axis=1, keepdims=True).astype(float)
            row_sums[row_sums == 0] = 1.0
            cm = cm / row_sums

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f" if normalised else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title("Kannada emotion model — confusion matrix" + ("" if not normalised else " (row-normalised)"))
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.tight_layout()
        filename = "confusion_matrix_normalised.png" if normalised else "confusion_matrix.png"
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=200)
        plt.close()
        return path

    def _plot_calibration(
        self,
        proba_before: np.ndarray,
        proba_after: np.ndarray,
        y_true: np.ndarray,
        n_bins: int = 10,
    ) -> str:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        plt.figure(figsize=(6, 5))
        for label, proba, colour in (
            ("before calibration", proba_before, "#DC2626"),
            ("after calibration", proba_after, "#16A34A"),
        ):
            confidence = proba.max(axis=1)
            correct = (proba.argmax(axis=1) == y_true).astype(float)
            xs, ys = [], []
            for low, high in zip(edges[:-1], edges[1:]):
                mask = (confidence > low) & (confidence <= high)
                if mask.any():
                    xs.append(float(confidence[mask].mean()))
                    ys.append(float(correct[mask].mean()))
            plt.plot(xs, ys, marker="o", label=label, color=colour)
        plt.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", label="perfect")
        plt.xlabel("Mean predicted confidence")
        plt.ylabel("Observed accuracy")
        plt.title("Reliability diagram")
        plt.legend()
        plt.tight_layout()
        path = os.path.join(self.output_dir, "calibration.png")
        plt.savefig(path, dpi=200)
        plt.close()
        return path

    def plot_model_comparison(self, models: Dict[str, Dict[str, Any]]) -> str:
        names = [name for name in ("keyword", "tfidf", "muril", "ensemble") if name in models]
        accs = [models[n]["accuracy"] for n in names]
        plt.figure(figsize=(7, 4))
        bars = plt.bar(names, accs, color=["#9CA3AF", "#2563EB", "#7C3AED", "#16A34A"][: len(names)])
        for bar, value in zip(bars, accs):
            plt.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center")
        plt.ylim(0, max(1.0, max(accs) + 0.08))
        plt.ylabel("Test accuracy")
        plt.title("Model comparison")
        plt.tight_layout()
        path = os.path.join(self.output_dir, "model_comparison.png")
        plt.savefig(path, dpi=200)
        plt.close()
        return path

    def write_metrics(self, metrics: Dict[str, Any]) -> str:
        path = os.path.join(self.output_dir, METRICS_FILENAME)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        log.info(f"[EvaluationAgent] Metrics written to: {path}")
        return path

    def write_leaderboard(self, metrics: Dict[str, Any]) -> str:
        lines = [
            "# Model leaderboard",
            "",
            "Generated from `artifacts/metrics.json`. Accuracy intervals are 95% bootstrap percentiles.",
            "",
            "| Model | Accuracy | 95% CI | Macro F1 | Weighted F1 |",
            "| :--- | ---: | :---: | ---: | ---: |",
        ]
        for name, values in metrics.get("models", {}).items():
            low, high = (values.get("accuracy_ci95") or [None, None])[:2]
            ci = f"{low:.3f}–{high:.3f}" if low is not None else "n/a"
            lines.append(
                f"| {name} | {values['accuracy']:.4f} | {ci} | {values['macro_f1']:.4f} | "
                f"{values.get('weighted_f1', float('nan')):.4f} |"
            )
        lines += [
            "",
            f"Ensemble TF-IDF weight (out-of-fold, training split): **{metrics.get('config', {}).get('tfidf_weight')}**",
            f"Calibration temperature (fitted on validation): **{metrics.get('config', {}).get('temperature')}**",
            "",
        ]
        robustness = metrics.get("robustness")
        if robustness and robustness.get("conditions"):
            lines += ["## Shortcut-resistance benchmark", "", "| Condition | Accuracy | Macro F1 |", "| :--- | ---: | ---: |"]
            for row in robustness["conditions"]:
                lines.append(f"| {row['condition']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} |")
            lines.append("")
        path = os.path.join(self.output_dir, "leaderboard.md")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        return path

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self,
        proba_tfidf: np.ndarray,
        proba_muril: np.ndarray,
        y_true: np.ndarray,
        class_names: List[str],
        tfidf_weight: float,
        temperature: float,
        extra_models: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Score all three models on the same held-out items and write every artifact.

        ``proba_*`` must already be aligned to ``class_names``.
        """
        log.info(
            f"[EvaluationAgent] Evaluating {len(y_true)} items "
            f"(weight={tfidf_weight:.2f}, temperature={temperature:.2f})"
        )

        pred_tfidf = proba_tfidf.argmax(axis=1)
        pred_muril = proba_muril.argmax(axis=1)

        raw_blend = self.blend(proba_tfidf, proba_muril, tfidf_weight)
        calibrated = apply_temperature(raw_blend, temperature)
        pred_ensemble = calibrated.argmax(axis=1)

        models: Dict[str, Dict[str, Any]] = {"tfidf": self.score(y_true, pred_tfidf), "muril": self.score(y_true, pred_muril)}
        models["ensemble"] = self.score(y_true, pred_ensemble)
        if extra_models:
            models.update(extra_models)

        # Per-class table (ensemble, calibrated).
        report_dict = classification_report(
            y_true, pred_ensemble, labels=list(range(len(class_names))),
            target_names=class_names, output_dict=True, zero_division=0,
        )
        per_class = [
            {
                "label": label,
                "precision": round(float(report_dict[label]["precision"]), 4),
                "recall": round(float(report_dict[label]["recall"]), 4),
                "f1": round(float(report_dict[label]["f1-score"]), 4),
                "support": int(report_dict[label]["support"]),
            }
            for label in class_names
        ]
        report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={"index": "label"})
        report_df.to_csv(os.path.join(self.output_dir, "classification_report.csv"), index=False, encoding="utf-8")

        ece_before = expected_calibration_error(raw_blend, y_true)
        ece_after = expected_calibration_error(calibrated, y_true)
        significance = mcnemar_test(y_true, pred_tfidf, pred_ensemble)

        self._plot_confusion_matrix(y_true, pred_ensemble, class_names, normalised=False)
        self._plot_confusion_matrix(y_true, pred_ensemble, class_names, normalised=True)
        self._plot_calibration(raw_blend, calibrated, y_true)

        metrics: Dict[str, Any] = {
            "models": models,
            "per_class": per_class,
            "calibration": {
                "temperature": round(float(temperature), 4),
                "ece_before": round(ece_before, 4),
                "ece_after": round(ece_after, 4),
            },
            "significance": {"mcnemar_tfidf_vs_ensemble": significance},
        }

        for row in per_class:
            log.info(
                f"[EvaluationAgent] {row['label']:>8}  P={row['precision']:.3f} "
                f"R={row['recall']:.3f} F1={row['f1']:.3f} n={row['support']}"
            )
        for name, values in models.items():
            log.info(f"[EvaluationAgent] {name:>8}: acc={values['accuracy']:.4f} macroF1={values['macro_f1']:.4f}")

        return metrics
