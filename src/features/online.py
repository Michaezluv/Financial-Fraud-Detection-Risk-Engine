"""Online point-in-time features that mirror the warehouse SQL semantics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd


def _as_utc(value: datetime | pd.Timestamp | str | None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp(datetime.now(timezone.utc))
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _strictly_before(history: pd.DataFrame, event_ts: pd.Timestamp, tx_id: str) -> pd.DataFrame:
    if history.empty:
        return history
    hist_ts = pd.to_datetime(history["event_ts"], utc=True)
    mask = (hist_ts < event_ts) | ((hist_ts == event_ts) & (history["tx_id"].astype(str) < str(tx_id)))
    return history.loc[mask]


def compute_online_features(
    transaction: dict[str, Any],
    history: pd.DataFrame,
) -> dict[str, Any]:
    """Compute velocity, baseline, and recency features using only prior rows.

    The current authorization is never included in its own aggregates. History
    rows at the same timestamp are ordered by ``tx_id`` to match the SQL tie
    break.
    """
    event_ts = _as_utc(transaction.get("event_ts"))
    tx_id = str(transaction.get("tx_id") or "live_current")
    amount = float(transaction["amount"])
    prior = _strictly_before(history.copy() if history is not None else pd.DataFrame(), event_ts, tx_id)
    if not prior.empty:
        prior = prior.copy()
        prior["event_ts"] = pd.to_datetime(prior["event_ts"], utc=True)
        prior["amount"] = pd.to_numeric(prior["amount"], errors="coerce").fillna(0.0)

    def _window(hours: int) -> tuple[int, float]:
        if prior.empty:
            return 0, 0.0
        start = event_ts - pd.Timedelta(hours=hours)
        window = prior.loc[prior["event_ts"] >= start]
        return int(len(window)), float(window["amount"].sum()) if len(window) else 0.0

    vel_1h_count, vel_1h_amount = _window(1)
    vel_6h_count, vel_6h_amount = _window(6)
    vel_24h_count, vel_24h_amount = _window(24)

    if prior.empty:
        user_hist_mean = amount
        user_hist_std = 0.0
        user_hist_count = 0
        seconds_since_last_tx = 604800.0
        is_first_tx = 1
        amount_zscore = 0.0
    else:
        amounts = prior["amount"].astype(float)
        user_hist_count = int(len(amounts))
        user_hist_mean = float(amounts.mean())
        user_hist_std = float(amounts.std(ddof=1)) if user_hist_count >= 2 else 0.0
        last_ts = prior["event_ts"].max()
        seconds_since_last_tx = float(max((event_ts - last_ts).total_seconds(), 0.0))
        is_first_tx = 0
        if user_hist_count < 2 or user_hist_std == 0.0:
            amount_zscore = 0.0
        else:
            amount_zscore = float((amount - user_hist_mean) / user_hist_std)

    hour = float(event_ts.hour)
    # pandas dayofweek: Monday=0; DuckDB DOW: Sunday=0. SQL already materializes
    # training features, so online cyclic encodings follow the pandas convention
    # used by CyclicTimeEncoder at serving time. Training also re-applies
    # CyclicTimeEncoder, so warehouse hour_sin columns are overwritten consistently.
    dow = float(event_ts.dayofweek)
    features = {
        "tx_id": tx_id,
        "user_id": str(transaction["user_id"]),
        "event_ts": event_ts.to_pydatetime(),
        "amount": amount,
        "log_amount": float(np.log1p(amount)),
        "merchant_category": str(transaction.get("merchant_category", "grocery")),
        "channel": str(transaction.get("channel", "ecom")),
        "country": str(transaction.get("country", "US")).upper(),
        "device_id": str(transaction.get("device_id", "unknown-device")),
        "hour_of_day": hour,
        "day_of_week": dow,
        "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "is_weekend": int(dow >= 5),
        "is_night": int(hour < 6 or hour >= 22),
        "vel_1h_count": vel_1h_count,
        "vel_1h_amount": vel_1h_amount,
        "vel_6h_count": vel_6h_count,
        "vel_6h_amount": vel_6h_amount,
        "vel_24h_count": vel_24h_count,
        "vel_24h_amount": vel_24h_amount,
        "amount_zscore": amount_zscore,
        "seconds_since_last_tx": seconds_since_last_tx,
        "user_hist_mean": user_hist_mean,
        "user_hist_std": user_hist_std,
        "user_hist_count": user_hist_count,
        "is_first_tx": is_first_tx,
        "is_fraud": int(transaction.get("is_fraud", 0) or 0),
        "source": str(transaction.get("source", "api")),
    }
    return features


def features_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert online feature dictionaries into a model-ready frame."""
    frame = pd.DataFrame(rows)
    if "event_ts" in frame.columns:
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    return frame
