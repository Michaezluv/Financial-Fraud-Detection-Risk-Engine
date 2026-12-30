"""Synthetic labeled transaction generator and real-time stream iterator."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import Settings, get_settings
from data.schemas import CanonicalTransaction


def _choice(rng: np.random.Generator, values: tuple[str, ...], p: np.ndarray | None = None) -> str:
    return str(rng.choice(np.array(values), p=p))


def generate_synthetic_transactions(
    settings: Settings | None = None,
    n_transactions: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a labeled card-payment ledger with realistic fraud signatures.

    Fraud is injected as a mixture of high-amount outliers, night-time bursts,
    cross-border card-not-present spend, and short-horizon velocity attacks.
    Prevalence is intentionally low so evaluation cannot hide behind accuracy.
    """
    cfg = settings or get_settings()
    n = int(n_transactions or cfg.synthetic_n_transactions)
    rng = np.random.default_rng(cfg.random_seed if seed is None else seed)
    n_users = cfg.synthetic_n_users
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    user_ids = np.array([f"user_{i:04d}" for i in range(n_users)])
    user_base_amount = rng.lognormal(mean=3.4, sigma=0.55, size=n_users)
    user_home = rng.choice(np.array(cfg.countries[:4]), size=n_users, p=[0.62, 0.16, 0.12, 0.10])
    user_device = np.array([f"dev_{i:04d}" for i in range(n_users)])

    # Assign transactions to users with mild heterogeneity in activity.
    activity = rng.dirichlet(np.ones(n_users) * 1.4)
    user_index = rng.choice(n_users, size=n, p=activity)

    offsets = np.sort(rng.uniform(0, cfg.synthetic_days * 24 * 3600, size=n))
    # Guarantee unique timestamps to keep point-in-time windows unambiguous.
    offsets = offsets + np.arange(n) * 1e-3

    records: list[dict[str, Any]] = []
    fraud_budget = max(1, int(round(n * cfg.synthetic_fraud_rate)))
    fraud_slots = set(rng.choice(np.arange(n), size=fraud_budget, replace=False).tolist())

    category_p = np.array([0.22, 0.12, 0.16, 0.08, 0.09, 0.07, 0.03, 0.05, 0.12, 0.06])
    channel_p = np.array([0.34, 0.38, 0.22, 0.06])

    for i in range(n):
        u = int(user_index[i])
        is_fraud = 1 if i in fraud_slots else 0
        ts = start + timedelta(seconds=float(offsets[i]))
        hour = ts.hour
        if is_fraud:
            amount = float(user_base_amount[u] * rng.uniform(4.5, 18.0) + rng.uniform(80, 900))
            category = _choice(rng, cfg.merchant_categories, p=np.array(
                [0.04, 0.04, 0.05, 0.12, 0.18, 0.14, 0.16, 0.18, 0.03, 0.06]
            ))
            channel = _choice(rng, cfg.channels, p=np.array([0.08, 0.52, 0.34, 0.06]))
            country = _choice(rng, cfg.countries) if rng.random() < 0.55 else str(user_home[u])
            device = f"dev_fraud_{rng.integers(0, 80):03d}" if rng.random() < 0.7 else str(user_device[u])
            if rng.random() < 0.45:
                ts = ts.replace(hour=int(rng.integers(0, 5)))
        else:
            amount = float(max(1.0, rng.lognormal(mean=np.log(user_base_amount[u]), sigma=0.35)))
            category = _choice(rng, cfg.merchant_categories, p=category_p)
            channel = _choice(rng, cfg.channels, p=channel_p)
            country = str(user_home[u]) if rng.random() < 0.92 else _choice(rng, cfg.countries)
            device = str(user_device[u]) if rng.random() < 0.9 else f"dev_shared_{rng.integers(0, 30):02d}"
            if hour < 6 and rng.random() < 0.7:
                ts = ts.replace(hour=int(rng.integers(8, 21)))

        row = CanonicalTransaction(
            tx_id=f"tx_{i:07d}",
            user_id=str(user_ids[u]),
            event_ts=ts,
            amount=round(amount, 2),
            merchant_category=category,
            channel=channel,
            country=country,
            device_id=device,
            is_fraud=is_fraud,
            source="synthetic",
        )
        records.append(row.model_dump())

    frame = pd.DataFrame.from_records(records)
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    frame = frame.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)
    return frame


def iter_realtime_stream(
    frame: pd.DataFrame,
    batch_size: int | None = None,
    settings: Settings | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield chronological micro-batches that emulate a real-time authorization stream."""
    cfg = settings or get_settings()
    size = int(batch_size or cfg.synthetic_stream_batch)
    ordered = frame.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)
    for start in range(0, len(ordered), size):
        yield ordered.iloc[start : start + size].copy()


def generate_stream_transaction(
    user_id: str,
    history_amount_mean: float,
    rng: np.random.Generator | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Create a single unlabeled authorization request for online scoring demos."""
    cfg = settings or get_settings()
    generator = rng or np.random.default_rng()
    amount = float(max(1.0, generator.lognormal(mean=np.log(max(history_amount_mean, 8.0)), sigma=0.4)))
    payload = CanonicalTransaction(
        tx_id=f"live_{generator.integers(10**10, 10**11)}",
        user_id=user_id,
        event_ts=datetime.now(timezone.utc),
        amount=round(amount, 2),
        merchant_category=_choice(generator, cfg.merchant_categories),
        channel=_choice(generator, cfg.channels),
        country=_choice(generator, cfg.countries[:4]),
        device_id=f"dev_live_{generator.integers(0, 999):03d}",
        is_fraud=0,
        source="api",
    )
    return payload.model_dump()
