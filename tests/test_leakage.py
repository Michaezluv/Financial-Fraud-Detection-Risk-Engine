"""Leakage tests for preprocessing, resampling, and velocity features."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from data.synthetic import generate_synthetic_transactions
from data.warehouse import Warehouse
from data.validators import validate_canonical_frame
from features.online import compute_online_features
from features.pipeline import build_feature_pipeline
from models.resampling import build_strategy_estimator, compare_imbalance_strategies


def test_scaler_and_encoder_fit_only_on_train() -> None:
    frame = generate_synthetic_transactions(n_transactions=1200, seed=7)
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    # Minimal PIT columns required by the feature pipeline.
    for column, value in {
        "log_amount": np.log1p(frame["amount"]),
        "hour_sin": 0.0,
        "hour_cos": 1.0,
        "dow_sin": 0.0,
        "dow_cos": 1.0,
        "is_weekend": 0,
        "is_night": 0,
        "vel_1h_count": 0,
        "vel_1h_amount": 0.0,
        "vel_6h_count": 0,
        "vel_6h_amount": 0.0,
        "vel_24h_count": 0,
        "vel_24h_amount": 0.0,
        "amount_zscore": 0.0,
        "seconds_since_last_tx": 100.0,
        "user_hist_mean": frame["amount"],
        "user_hist_std": 1.0,
        "user_hist_count": 3,
        "is_first_tx": 0,
    }.items():
        frame[column] = value

    train = frame.iloc[:800].copy()
    test = frame.iloc[800:].copy()
    # Shift test amounts so a leaked scaler would move.
    test["amount"] = test["amount"] * 8.0
    pipeline = build_feature_pipeline()
    pipeline.fit(train, train["is_fraud"])
    train_prepared = pipeline.pipeline_.named_steps["prepare"].transform(train)
    numeric_cols = list(pipeline.settings.numeric_features)
    train_means = train_prepared[numeric_cols].astype(float).mean().to_numpy()
    np.testing.assert_allclose(pipeline.scaler_mean_, train_means, rtol=1e-6, atol=1e-6)

    full = pd.concat([train, test], ignore_index=True)
    leaked = build_feature_pipeline()
    leaked.fit(full, full["is_fraud"])
    assert not np.allclose(pipeline.scaler_mean_, leaked.scaler_mean_)

    encoder = (
        pipeline.pipeline_.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    train_categories = set(train["merchant_category"].astype(str).unique())
    fitted_categories = set(encoder.categories_[0].astype(str))
    assert fitted_categories == train_categories


def test_smote_is_inside_pipeline_and_cv_folds() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 6))
    y = np.array([0] * 220 + [1] * 20)
    estimator = build_strategy_estimator("smote", random_state=0, y_train=y)
    assert isinstance(estimator, ImbPipeline)
    assert isinstance(estimator.named_steps["sampler"], SMOTE)

    seen_fit_sizes: list[int] = []
    original = SMOTE.fit_resample

    def _spy(self, X_in, y_in, **kwargs):  # type: ignore[no-untyped-def]
        seen_fit_sizes.append(len(y_in))
        return original(self, X_in, y_in, **kwargs)

    SMOTE.fit_resample = _spy  # type: ignore[method-assign]
    try:
        compare_imbalance_strategies(X, y, n_splits=3, random_state=0)
    finally:
        SMOTE.fit_resample = original  # type: ignore[method-assign]

    assert seen_fit_sizes, "SMOTE was never invoked"
    assert max(seen_fit_sizes) < len(y)
    assert all(size < len(y) for size in seen_fit_sizes)


def test_velocity_features_ignore_current_and_future_rows(tmp_path) -> None:  # type: ignore[no-untyped-def]
    start = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    rows = []
    amounts = [10.0, 20.0, 30.0, 999.0]
    for i, amount in enumerate(amounts):
        rows.append(
            {
                "tx_id": f"tx_{i}",
                "user_id": "user_leak",
                "event_ts": start + timedelta(minutes=25 * i),
                "amount": amount,
                "merchant_category": "grocery",
                "channel": "ecom",
                "country": "US",
                "device_id": "dev",
                "is_fraud": 0,
                "source": "synthetic",
            }
        )
    # A future high-amount row must not affect the third transaction.
    frame = pd.DataFrame(rows)
    report = validate_canonical_frame(frame, dataset="leakage_fixture")
    assert report.passed

    from config import Settings

    settings = Settings(
        warehouse_dir=tmp_path,
        duckdb_path=tmp_path / "leak.duckdb",
        sqlite_path=tmp_path / "leak.sqlite",
        artifacts_dir=tmp_path / "artifacts",
        raw_dir=tmp_path / "raw",
    )
    settings.ensure_directories()
    warehouse = Warehouse(settings)
    warehouse.write_transactions(frame)
    features = warehouse.compute_point_in_time_features()
    third = features.loc[features["tx_id"] == "tx_2"].iloc[0]
    assert int(third["vel_1h_count"]) == 2
    assert float(third["vel_1h_amount"]) == 30.0
    assert float(third["user_hist_mean"]) == 15.0
    first = features.loc[features["tx_id"] == "tx_0"].iloc[0]
    assert int(first["vel_1h_count"]) == 0
    assert int(first["is_first_tx"]) == 1

    online = compute_online_features(rows[2], frame)
    assert online["vel_1h_count"] == 2
    assert online["vel_1h_amount"] == 30.0
    assert online["user_hist_count"] == 2
