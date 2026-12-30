"""Single settings module for the fraud detection and risk analytics engine."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime, training, and decisioning configuration.

    All services (ingest, train, API, dashboard) read this object so that
    thresholds, paths, and cost parameters cannot drift across processes.
    """

    model_config = SettingsConfigDict(
        env_prefix="FRAUD_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "Sovereign Fraud Detection and Risk Analytics Engine"
    environment: Literal["demo", "staging", "production"] = "demo"
    random_seed: int = 42

    root_dir: Path = ROOT
    raw_dir: Path = ROOT / "data" / "raw"
    warehouse_dir: Path = ROOT / "data" / "warehouse"
    sql_dir: Path = ROOT / "sql"
    artifacts_dir: Path = ROOT / "artifacts"

    duckdb_path: Path = ROOT / "data" / "warehouse" / "fraud.duckdb"
    sqlite_path: Path = ROOT / "data" / "warehouse" / "serving.sqlite"

    ulb_filename: str = "creditcard.csv"
    ieee_transaction_filename: str = "train_transaction.csv"
    ieee_identity_filename: str = "train_identity.csv"

    synthetic_n_transactions: int = 36_000
    synthetic_n_users: int = 420
    synthetic_fraud_rate: float = 0.0045
    synthetic_days: int = 28
    synthetic_stream_batch: int = 250

    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15

    optuna_trials: int = 8
    cv_folds: int = 3
    optuna_timeout_sec: int = 90
    max_optuna_rows: int = 12_000

    customer_friction_cost: float = 18.0
    default_threshold: float = 0.5
    top_k_precision: int = 100
    recall_at_fpr: float = 0.01

    risk_approve_max: int = 299
    risk_step_up_max: int = 549
    risk_manual_max: int = 799
    supervised_weight: float = 0.78
    anomaly_weight: float = 0.22

    shap_background_size: int = 80
    scored_sample_size: int = 1_500
    api_warmup_requests: int = 25
    latency_target_p95_ms: float = 50.0

    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    merchant_categories: tuple[str, ...] = (
        "grocery",
        "fuel",
        "restaurant",
        "travel",
        "electronics",
        "gaming",
        "crypto",
        "luxury",
        "utilities",
        "healthcare",
    )
    channels: tuple[str, ...] = ("card_present", "ecom", "mobile", "atm")
    countries: tuple[str, ...] = ("US", "GB", "DE", "NG", "AE", "SG", "BR", "IN")

    numeric_features: tuple[str, ...] = (
        "amount",
        "log_amount",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "is_night",
        "vel_1h_count",
        "vel_1h_amount",
        "vel_6h_count",
        "vel_6h_amount",
        "vel_24h_count",
        "vel_24h_amount",
        "amount_zscore",
        "seconds_since_last_tx",
        "user_hist_mean",
        "user_hist_std",
        "user_hist_count",
        "is_first_tx",
        "merchant_risk",
        "channel_risk",
        "country_risk",
    )
    categorical_features: tuple[str, ...] = (
        "merchant_category",
        "channel",
        "country",
    )

    def ensure_directories(self) -> None:
        """Create warehouse, artifact, and raw directories if missing."""
        self.warehouse_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    @property
    def ulb_path(self) -> Path:
        return self.raw_dir / self.ulb_filename

    @property
    def ieee_transaction_path(self) -> Path:
        return self.raw_dir / self.ieee_transaction_filename

    @property
    def ieee_identity_path(self) -> Path:
        return self.raw_dir / self.ieee_identity_filename

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "model_bundle.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    @property
    def scored_sample_path(self) -> Path:
        return self.artifacts_dir / "scored_sample.csv"

    @property
    def feature_names_path(self) -> Path:
        return self.artifacts_dir / "feature_names.json"

    @property
    def latency_path(self) -> Path:
        return self.artifacts_dir / "latency.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    settings = Settings()
    settings.ensure_directories()
    return settings
