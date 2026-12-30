"""Train the fraud engine end to end and write serving artifacts."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import get_settings
from data.ingest import run_ingest
from data.warehouse import Warehouse
from evaluation.cost_matrix import CostMatrixOptimizer
from evaluation.metrics import ACCURACY_MISLEADING_NOTE, compute_classification_metrics
from features.pipeline import build_feature_pipeline
from models.anomaly import AnomalyEnsemble
from models.bundle import ModelBundle, save_bundle
from models.hybrid import HybridFraudModel
from models.resampling import compare_imbalance_strategies
from models.supervised import train_supervised_zoo
from risk_engine.scorer import RiskScorer


def _time_split(frame: pd.DataFrame, train_frac: float, val_frac: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:val_end].copy(), ordered.iloc[val_end:].copy()


def _ensure_tree_champion(name: str, candidates: dict[str, Any]) -> str:
    """SHAP TreeExplainer requires a tree champion; fall back to the best tree."""
    if name in {"xgboost", "lightgbm", "random_forest"}:
        return name
    tree_names = ["xgboost", "lightgbm", "random_forest"]
    return tree_names[0]


def train() -> dict[str, Any]:
    """Run ingest, feature materialization, model selection, and artifact export."""
    settings = get_settings()
    settings.ensure_directories()
    ingest_summary = run_ingest(settings)
    warehouse = Warehouse(settings)
    features = warehouse.read_features()

    train_df, val_df, test_df = _time_split(
        features, settings.train_fraction, settings.val_fraction
    )
    pipeline = build_feature_pipeline(settings)
    y_train = train_df["is_fraud"].astype(int).to_numpy()
    X_train = pipeline.fit_transform(train_df, y_train)
    X_val = pipeline.transform(val_df)
    X_test = pipeline.transform(test_df)
    y_val = val_df["is_fraud"].astype(int).to_numpy()
    y_test = test_df["is_fraud"].astype(int).to_numpy()

    imbalance = compare_imbalance_strategies(
        X_train, y_train, n_splits=settings.cv_folds, random_state=settings.random_seed
    )
    zoo = train_supervised_zoo(X_train, y_train, settings)

    val_scores: dict[str, float] = {}
    for name, payload in zoo.items():
        proba = payload["model"].predict_proba(X_val)[:, 1]
        val_scores[name] = float(average_precision_score(y_val, proba)) if y_val.sum() else 0.0

    champion_name = max(val_scores, key=val_scores.get)
    serving_name = _ensure_tree_champion(champion_name, zoo)
    if serving_name != champion_name:
        serving_name = max(
            {k: v for k, v in val_scores.items() if k != "logistic_regression"},
            key=lambda k: val_scores[k],
        )
    champion = zoo[serving_name]["model"]

    anomaly = AnomalyEnsemble(
        random_state=settings.random_seed,
        contamination=min(0.05, max(0.002, float(y_train.mean()) * 2.0)),
    )
    legit_mask = y_train == 0
    anomaly.fit(X_train[legit_mask] if legit_mask.sum() > 50 else X_train)

    hybrid = HybridFraudModel(
        supervised_model=champion,
        anomaly=anomaly,
        supervised_weight=settings.supervised_weight,
        anomaly_weight=settings.anomaly_weight,
        model_name=serving_name,
    )
    hybrid.fit_calibrator(X_val, y_val)

    val_hybrid = hybrid.score_matrix(X_val)["hybrid"]
    test_scores = hybrid.score_matrix(X_test)
    optimizer = CostMatrixOptimizer(customer_friction_cost=settings.customer_friction_cost)
    cost_result = optimizer.optimize(y_val, val_hybrid, val_df["amount"].to_numpy())
    threshold = float(cost_result["optimal_threshold"])

    test_metrics = compute_classification_metrics(
        y_test,
        test_scores["hybrid"],
        threshold=threshold,
        top_k=settings.top_k_precision,
        max_fpr=settings.recall_at_fpr,
    )
    test_cost = optimizer.optimize(y_test, test_scores["hybrid"], test_df["amount"].to_numpy())

    scorer = RiskScorer(settings)
    sample = pd.concat([val_df, test_df], ignore_index=True)
    if len(sample) > settings.scored_sample_size:
        sample = sample.sample(n=settings.scored_sample_size, random_state=settings.random_seed)
    sample_scores = hybrid.score_matrix(pipeline.transform(sample))
    decisions = [
        scorer.score(float(p), float(a))
        for p, a in zip(sample_scores["probability"], sample_scores["anomaly"], strict=True)
    ]
    scored = sample[
        ["tx_id", "user_id", "event_ts", "amount", "merchant_category", "channel", "country", "is_fraud"]
    ].copy()
    scored["fraud_probability"] = sample_scores["probability"]
    scored["anomaly_score"] = sample_scores["anomaly"]
    scored["hybrid_score"] = sample_scores["hybrid"]
    scored["risk_score"] = [d.risk_score for d in decisions]
    scored["decision"] = [d.decision for d in decisions]
    scored.to_csv(settings.scored_sample_path, index=False)

    background_n = min(settings.shap_background_size, len(X_train))
    rng = np.random.default_rng(settings.random_seed)
    background = X_train[rng.choice(len(X_train), size=background_n, replace=False)]

    metrics: dict[str, Any] = {
        "ingest": ingest_summary,
        "split": {
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "train_fraud_rate": float(y_train.mean()),
            "test_fraud_rate": float(y_test.mean()),
        },
        "imbalance_comparison": imbalance,
        "validation_pr_auc": val_scores,
        "leaderboard_champion": champion_name,
        "serving_model": serving_name,
        "model_info": {name: payload["info"] for name, payload in zoo.items()},
        "cost_optimization_validation": {
            k: v for k, v in cost_result.items() if k != "curve"
        },
        "cost_curve_validation": cost_result["curve"],
        "test_metrics": test_metrics,
        "test_cost": {k: v for k, v in test_cost.items() if k != "curve"},
        "accuracy_misleading_note": ACCURACY_MISLEADING_NOTE,
        "feature_names": pipeline.feature_names_,
        "scaler_mean": pipeline.scaler_mean_.tolist(),
    }

    bundle = ModelBundle(
        feature_pipeline=pipeline,
        hybrid=hybrid,
        feature_names=list(pipeline.feature_names_),
        metrics=metrics,
        background=background,
        optimal_threshold=threshold,
        source=str(ingest_summary["source"]),
    )
    save_bundle(bundle, settings)
    settings.metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    settings.feature_names_path.write_text(
        json.dumps(pipeline.feature_names_, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    metrics = train()
    test = metrics["test_metrics"]
    print(
        json.dumps(
            {
                "serving_model": metrics["serving_model"],
                "pr_auc": test["pr_auc"],
                "precision": test["precision"],
                "recall": test["recall"],
                "f1": test["f1"],
                "fpr": test["fpr"],
                "optimal_threshold": metrics["cost_optimization_validation"]["optimal_threshold"],
                "source": metrics["ingest"]["source"],
                "n_transactions": metrics["ingest"]["n_transactions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
