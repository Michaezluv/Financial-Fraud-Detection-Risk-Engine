"""Imbalance strategies evaluated with resampling strictly inside CV folds."""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold


def _positive_weight(y: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    return float(n_neg / n_pos)


def build_strategy_estimator(strategy: str, random_state: int, y_train: np.ndarray) -> Any:
    """Return an estimator or imblearn pipeline for one imbalance strategy.

    SMOTE, ADASYN, and RandomUnderSampler live inside an ``ImbPipeline`` so
    that ``fit`` on a CV training fold cannot resample validation rows.
    ``scale_pos_weight`` is expressed as class-weighted logistic regression.
    """
    base = LogisticRegression(
        max_iter=400,
        solver="lbfgs",
        class_weight="balanced",
        random_state=random_state,
    )
    if strategy == "smote":
        k_neighbors = int(min(5, max(1, int(np.asarray(y_train).sum()) - 1)))
        return ImbPipeline(
            steps=[
                ("sampler", SMOTE(random_state=random_state, k_neighbors=k_neighbors)),
                ("clf", LogisticRegression(max_iter=400, solver="lbfgs", random_state=random_state)),
            ]
        )
    if strategy == "adasyn":
        n_neighbors = int(min(5, max(1, int(np.asarray(y_train).sum()) - 1)))
        return ImbPipeline(
            steps=[
                ("sampler", ADASYN(random_state=random_state, n_neighbors=n_neighbors)),
                ("clf", LogisticRegression(max_iter=400, solver="lbfgs", random_state=random_state)),
            ]
        )
    if strategy == "random_under":
        return ImbPipeline(
            steps=[
                ("sampler", RandomUnderSampler(random_state=random_state)),
                ("clf", LogisticRegression(max_iter=400, solver="lbfgs", random_state=random_state)),
            ]
        )
    if strategy == "scale_pos_weight":
        return LogisticRegression(
            max_iter=400,
            solver="lbfgs",
            class_weight={0: 1.0, 1: _positive_weight(y_train)},
            random_state=random_state,
        )
    if strategy == "class_weight_balanced":
        return base
    raise ValueError(f"Unknown imbalance strategy: {strategy}")


def compare_imbalance_strategies(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Stratified CV comparison of SMOTE, ADASYN, undersampling, and weighting.

    Each fold clones the estimator, fits it only on the training indices, and
    scores the untouched validation indices. Resamplers never see the held-out
    fold, which is the leakage mode this comparison is designed to prevent.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    strategies = ["smote", "adasyn", "random_under", "scale_pos_weight"]
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results: dict[str, Any] = {}
    for strategy in strategies:
        fold_scores: list[float] = []
        for train_idx, val_idx in splitter.split(X, y):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            estimator = build_strategy_estimator(strategy, random_state, y_train)
            fitted = clone(estimator) if not hasattr(estimator, "steps") else estimator
            # ImbPipeline is not always clone-safe across imblearn versions when
            # neighbor counts depend on y_train; rebuild from the fold labels.
            fitted = build_strategy_estimator(strategy, random_state, y_train)
            fitted.fit(X_train, y_train)
            if hasattr(fitted, "predict_proba"):
                scores = fitted.predict_proba(X_val)[:, 1]
            else:
                scores = fitted.decision_function(X_val)
            fold_scores.append(float(average_precision_score(y_val, scores)))
        results[strategy] = {
            "mean_pr_auc": float(np.mean(fold_scores)),
            "std_pr_auc": float(np.std(fold_scores)),
            "fold_pr_auc": fold_scores,
            "resampling_inside_cv": strategy in {"smote", "adasyn", "random_under"},
        }
    winner = max(results.items(), key=lambda item: item[1]["mean_pr_auc"])[0]
    return {"strategies": results, "winner": winner}
