"""End-to-end ingest: resolve source, validate, and persist the warehouse."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from config import Settings, get_settings
from data.loaders import resolve_training_frame
from data.validators import validate_canonical_frame
from data.warehouse import Warehouse


def run_ingest(settings: Settings | None = None) -> dict[str, Any]:
    """Load the best available labeled source, validate it, and write DuckDB.

    The default path generates synthetic labeled transactions and never
    requires a network download.
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()
    frame, source = resolve_training_frame(cfg)
    canonical_cols = [
        "tx_id",
        "user_id",
        "event_ts",
        "amount",
        "merchant_category",
        "channel",
        "country",
        "device_id",
        "is_fraud",
        "source",
    ]
    extra_cols = [c for c in frame.columns if c not in canonical_cols]
    report = validate_canonical_frame(frame[canonical_cols], dataset=source)
    report.raise_if_failed()

    warehouse = Warehouse(cfg)
    warehouse.write_transactions(frame)
    features = warehouse.compute_point_in_time_features()

    summary = {
        "source": source,
        "n_transactions": int(len(frame)),
        "n_users": int(frame["user_id"].nunique()),
        "fraud_rate": float(frame["is_fraud"].mean()),
        "n_fraud": int(frame["is_fraud"].sum()),
        "validation": report.to_dict(),
        "n_feature_rows": int(len(features)),
        "extra_columns": extra_cols,
        "warehouse": str(cfg.duckdb_path),
    }
    (cfg.artifacts_dir / "ingest_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def load_feature_frame(settings: Settings | None = None) -> pd.DataFrame:
    """Return materialized point-in-time features, ingesting first if needed."""
    cfg = settings or get_settings()
    warehouse = Warehouse(cfg)
    try:
        return warehouse.read_features()
    except Exception:
        run_ingest(cfg)
        return warehouse.read_features()
