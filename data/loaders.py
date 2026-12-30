"""Loaders for ULB, IEEE-CIS, and the synthetic default path.

Public files are used only when they already exist under data/raw. The default
demo path never downloads datasets.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import Settings, get_settings
from data.schemas import IEEETransactionRow, ULBCreditCardRow
from data.synthetic import generate_synthetic_transactions
from data.validators import validate_ieee_frame, validate_ulb_frame


ULB_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
IEEE_EPOCH = datetime(2017, 12, 1, tzinfo=timezone.utc)


def _pseudo_user_from_ulb(row: pd.Series) -> str:
    """Derive a stable pseudo-cardholder from PCA signature buckets.

    ULB does not publish a customer identifier. Velocity features still need a
    partition key, so we hash quantized V1/V2/V3 into a finite card proxy and
    document that this is a reconstruction, not a true account id.
    """
    key = (
        int(np.clip(np.round(row["V1"] * 2.0), -40, 40)),
        int(np.clip(np.round(row["V2"] * 2.0), -40, 40)),
        int(np.clip(np.round(row["V3"]), -30, 30)),
    )
    return f"ulb_card_{abs(hash(key)) % 8_000:04d}"


def load_ulb_creditcard(path: Path) -> pd.DataFrame:
    """Load and map the ULB Credit Card Fraud CSV onto the canonical schema."""
    raw = pd.read_csv(path)
    report = validate_ulb_frame(raw)
    report.raise_if_failed()
    sample = raw.head(5).to_dict(orient="records")
    for record in sample:
        ULBCreditCardRow.model_validate(record)

    mapped = pd.DataFrame(
        {
            "tx_id": [f"ulb_{i:07d}" for i in range(len(raw))],
            "user_id": raw.apply(_pseudo_user_from_ulb, axis=1),
            "event_ts": [ULB_EPOCH + timedelta(seconds=float(t)) for t in raw["Time"]],
            "amount": raw["Amount"].clip(lower=0.01).astype(float),
            "merchant_category": np.where(raw["Amount"] > 200, "electronics", "grocery"),
            "channel": "ecom",
            "country": "EU",
            "device_id": "ulb_unknown",
            "is_fraud": raw["Class"].astype(int),
            "source": "ulb",
        }
    )
    for i in range(1, 29):
        mapped[f"V{i}"] = raw[f"V{i}"].astype(float)
    mapped["event_ts"] = pd.to_datetime(mapped["event_ts"], utc=True)
    return mapped.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)


def load_ieee_cis(transaction_path: Path, identity_path: Path | None = None) -> pd.DataFrame:
    """Load IEEE-CIS transactions and optional identity attributes."""
    raw = pd.read_csv(transaction_path)
    report = validate_ieee_frame(raw)
    report.raise_if_failed()
    if identity_path is not None and identity_path.exists():
        identity = pd.read_csv(identity_path)
        raw = raw.merge(identity, on="TransactionID", how="left")

    sample = raw.head(5).to_dict(orient="records")
    for record in sample:
        IEEETransactionRow.model_validate(record)

    card = raw["card1"].fillna(-1).astype(int).astype(str)
    product = raw["ProductCD"].fillna("W").astype(str)
    channel = raw["card6"].fillna("credit").astype(str).str.lower().map(
        {"debit": "card_present", "credit": "ecom"}
    ).fillna("ecom")
    country = np.where(raw.get("addr2", pd.Series(index=raw.index)).fillna(87).astype(int) == 87, "US", "XX")
    device = raw["DeviceInfo"].fillna("ieee_unknown").astype(str) if "DeviceInfo" in raw.columns else "ieee_unknown"

    mapped = pd.DataFrame(
        {
            "tx_id": raw["TransactionID"].astype(str).map(lambda v: f"ieee_{v}"),
            "user_id": "ieee_card_" + card,
            "event_ts": [IEEE_EPOCH + timedelta(seconds=int(t)) for t in raw["TransactionDT"]],
            "amount": raw["TransactionAmt"].astype(float),
            "merchant_category": product,
            "channel": channel,
            "country": country,
            "device_id": device,
            "is_fraud": raw["isFraud"].astype(int),
            "source": "ieee_cis",
        }
    )
    mapped["event_ts"] = pd.to_datetime(mapped["event_ts"], utc=True)
    return mapped.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)


def resolve_training_frame(settings: Settings | None = None) -> tuple[pd.DataFrame, str]:
    """Prefer local public files when present; otherwise generate synthetic data."""
    cfg = settings or get_settings()
    if cfg.ieee_transaction_path.exists():
        identity = cfg.ieee_identity_path if cfg.ieee_identity_path.exists() else None
        return load_ieee_cis(cfg.ieee_transaction_path, identity), "ieee_cis"
    if cfg.ulb_path.exists():
        return load_ulb_creditcard(cfg.ulb_path), "ulb"
    return generate_synthetic_transactions(cfg), "synthetic"
