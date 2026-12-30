"""Pydantic schemas for public fraud datasets and the canonical transaction record."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


CANONICAL_COLUMNS: tuple[str, ...] = (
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
)


class CanonicalTransaction(BaseModel):
    """Canonical labeled transaction used by the warehouse and feature SQL."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tx_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    event_ts: datetime
    amount: float = Field(gt=0.0, le=1_000_000.0)
    merchant_category: str = Field(min_length=1, max_length=64)
    channel: str = Field(min_length=1, max_length=32)
    country: str = Field(min_length=2, max_length=8)
    device_id: str = Field(min_length=1, max_length=64)
    is_fraud: int = Field(ge=0, le=1)
    source: Literal["synthetic", "ulb", "ieee_cis", "api"] = "synthetic"

    @field_validator("event_ts")
    @classmethod
    def _ensure_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @field_validator("country")
    @classmethod
    def _upper_country(cls, value: str) -> str:
        return value.upper()


class ULBCreditCardRow(BaseModel):
    """ULB Credit Card Fraud schema: Time, V1-V28, Amount, Class."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    Time: float = Field(ge=0.0)
    Amount: float = Field(ge=0.0)
    Class: int = Field(ge=0, le=1)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


class IEEETransactionRow(BaseModel):
    """IEEE-CIS transaction table core fields (identity join is optional)."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    TransactionID: int
    isFraud: int = Field(ge=0, le=1)
    TransactionDT: int = Field(ge=0)
    TransactionAmt: float = Field(gt=0.0)
    ProductCD: str | None = None
    card1: float | None = None
    card2: float | None = None
    card3: float | None = None
    card4: str | None = None
    card5: float | None = None
    card6: str | None = None
    addr1: float | None = None
    addr2: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_empty_strings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for key, value in list(cleaned.items()):
            if value == "" or (isinstance(value, float) and value != value):
                cleaned[key] = None
        return cleaned


class PredictRequest(BaseModel):
    """Online scoring payload accepted by the FastAPI service."""

    model_config = ConfigDict(extra="forbid")

    tx_id: str | None = Field(default=None, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    event_ts: datetime | None = None
    amount: float = Field(gt=0.0, le=1_000_000.0)
    merchant_category: str = Field(default="grocery", min_length=1, max_length=64)
    channel: str = Field(default="ecom", min_length=1, max_length=32)
    country: str = Field(default="US", min_length=2, max_length=8)
    device_id: str = Field(default="unknown-device", min_length=1, max_length=64)

    @field_validator("country")
    @classmethod
    def _upper_country(cls, value: str) -> str:
        return value.upper()


class BatchScoreRequest(BaseModel):
    """Batch scoring request with a bounded payload size."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[PredictRequest] = Field(min_length=1, max_length=500)
