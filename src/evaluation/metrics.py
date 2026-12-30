"""Fraud-specific ranking and operating-point metrics.

Accuracy is reported only as a cautionary diagnostic. When fraud prevalence is
below 0.2 percent, a constant legitimate classifier already exceeds 99.8
percent accuracy while detecting zero attacks. Model selection therefore uses
PR-AUC / average precision, recall at a controlled false-positive rate, and
precision in the top-K alert queue.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)


ACCURACY_MISLEADING_NOTE = (
    "Accuracy is misleading when fraud prevalence is under 0.2%. A model that "
    "labels every transaction legitimate achieves accuracy above 99.8% and "
    "still misses every fraud. Operating decisions must be judged with PR-AUC, "
    "recall at a fixed FPR, precision at top-K, and expected monetary cost."
)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> dict[str, float]:
    """Return recall at the highest threshold whose FPR does not exceed ``max_fpr``."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    eligible = np.where(fpr <= max_fpr)[0]
    if eligible.size == 0:
        return {"recall": 0.0, "fpr": 0.0, "threshold": 1.0}
    idx = int(eligible[-1])
    threshold = float(thresholds[idx]) if idx < len(thresholds) else 1.0
    return {"recall": float(tpr[idx]), "fpr": float(fpr[idx]), "threshold": threshold}


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> dict[str, float]:
    """Precision among the K highest-scoring transactions."""
    n = len(y_true)
    k = int(max(1, min(k, n)))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    hits = float(np.asarray(y_true)[order].sum())
    return {"k": float(k), "precision": hits / k, "n_fraud_in_top_k": hits}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    top_k: int = 100,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Compute the full fraud evaluation panel at a chosen threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, y_score)) if y_true.sum() else 0.0
    prevalence = float(y_true.mean()) if len(y_true) else 0.0
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_score)
    return {
        "threshold": float(threshold),
        "prevalence": prevalence,
        "pr_auc": pr_auc,
        "average_precision": pr_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": _safe_div(fp, fp + tn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_misleading_note": ACCURACY_MISLEADING_NOTE,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "recall_at_1pct_fpr": recall_at_fpr(y_true, y_score, max_fpr=max_fpr),
        "precision_at_top_k": precision_at_k(y_true, y_score, top_k),
        "pr_curve": {
            "precision": precision_curve.astype(float).tolist()[:400],
            "recall": recall_curve.astype(float).tolist()[:400],
        },
    }
