"""Supervised trainers: logistic baseline and Optuna-tuned tree ensembles."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from config import Settings, get_settings

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cv_pr_auc(
    builder: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
) -> float:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: list[float] = []
    for train_idx, val_idx in splitter.split(X, y):
        model = builder()
        model.fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[val_idx])[:, 1]
        scores.append(float(average_precision_score(y[val_idx], proba)))
    return float(np.mean(scores))


def train_logistic_baseline(X: np.ndarray, y: np.ndarray, seed: int) -> LogisticRegression:
    """Class-weighted logistic regression baseline."""
    model = LogisticRegression(
        max_iter=500,
        solver="lbfgs",
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(X, y)
    return model


def _subsample(
    X: np.ndarray, y: np.ndarray, max_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= max_rows:
        return X, y
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = min(len(pos), max(20, int(max_rows * max(y.mean(), 0.01))))
    n_neg = min(len(neg), max_rows - n_pos)
    chosen = np.concatenate(
        [rng.choice(pos, size=n_pos, replace=False), rng.choice(neg, size=n_neg, replace=False)]
    )
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def tune_xgboost(X: np.ndarray, y: np.ndarray, settings: Settings) -> tuple[XGBClassifier, dict[str, Any]]:
    Xs, ys = _subsample(X, y, settings.max_optuna_rows, settings.random_seed)
    scale = float(max((ys == 0).sum(), 1) / max((ys == 1).sum(), 1))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 180),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 8.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        }

        def builder() -> XGBClassifier:
            return XGBClassifier(
                **params,
                objective="binary:logistic",
                eval_metric="aucpr",
                scale_pos_weight=scale,
                tree_method="hist",
                n_jobs=1,
                random_state=settings.random_seed,
            )

        return _cv_pr_auc(builder, Xs, ys, settings.cv_folds, settings.random_seed)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.random_seed))
    study.optimize(objective, n_trials=settings.optuna_trials, timeout=settings.optuna_timeout_sec, show_progress_bar=False)
    best = dict(study.best_params)
    model = XGBClassifier(
        **best,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=float(max((y == 0).sum(), 1) / max((y == 1).sum(), 1)),
        tree_method="hist",
        n_jobs=1,
        random_state=settings.random_seed,
    )
    model.fit(X, y)
    return model, {"best_params": best, "best_cv_pr_auc": float(study.best_value), "n_trials": len(study.trials)}


def tune_lightgbm(X: np.ndarray, y: np.ndarray, settings: Settings) -> tuple[LGBMClassifier, dict[str, Any]]:
    Xs, ys = _subsample(X, y, settings.max_optuna_rows, settings.random_seed)
    scale = float(max((ys == 0).sum(), 1) / max((ys == 1).sum(), 1))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 180),
            "num_leaves": trial.suggest_int("num_leaves", 15, 48),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }

        def builder() -> LGBMClassifier:
            return LGBMClassifier(
                **params,
                objective="binary",
                scale_pos_weight=scale,
                n_jobs=1,
                random_state=settings.random_seed,
                verbosity=-1,
                force_col_wise=True,
            )

        return _cv_pr_auc(builder, Xs, ys, settings.cv_folds, settings.random_seed)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.random_seed))
    study.optimize(objective, n_trials=settings.optuna_trials, timeout=settings.optuna_timeout_sec, show_progress_bar=False)
    best = dict(study.best_params)
    model = LGBMClassifier(
        **best,
        objective="binary",
        scale_pos_weight=float(max((y == 0).sum(), 1) / max((y == 1).sum(), 1)),
        n_jobs=1,
        random_state=settings.random_seed,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(X, y)
    return model, {"best_params": best, "best_cv_pr_auc": float(study.best_value), "n_trials": len(study.trials)}


def tune_random_forest(
    X: np.ndarray, y: np.ndarray, settings: Settings
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    Xs, ys = _subsample(X, y, settings.max_optuna_rows, settings.random_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 180),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }

        def builder() -> RandomForestClassifier:
            return RandomForestClassifier(
                **params,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=settings.random_seed,
            )

        return _cv_pr_auc(builder, Xs, ys, settings.cv_folds, settings.random_seed)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.random_seed))
    study.optimize(objective, n_trials=settings.optuna_trials, timeout=settings.optuna_timeout_sec, show_progress_bar=False)
    best = dict(study.best_params)
    model = RandomForestClassifier(
        **best,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=settings.random_seed,
    )
    model.fit(X, y)
    return model, {"best_params": best, "best_cv_pr_auc": float(study.best_value), "n_trials": len(study.trials)}


def train_supervised_zoo(
    X: np.ndarray, y: np.ndarray, settings: Settings | None = None
) -> dict[str, Any]:
    """Train the logistic baseline and three Optuna-tuned tree models."""
    cfg = settings or get_settings()
    logistic = train_logistic_baseline(X, y, cfg.random_seed)
    xgb, xgb_info = tune_xgboost(X, y, cfg)
    lgbm, lgbm_info = tune_lightgbm(X, y, cfg)
    rf, rf_info = tune_random_forest(X, y, cfg)
    return {
        "logistic_regression": {"model": logistic, "info": {"class_weight": "balanced"}},
        "xgboost": {"model": xgb, "info": xgb_info},
        "lightgbm": {"model": lgbm, "info": lgbm_info},
        "random_forest": {"model": rf, "info": rf_info},
    }
