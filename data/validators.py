"""Typed, Great Expectations-style data quality checks for ingested frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from data.schemas import CANONICAL_COLUMNS, CanonicalTransaction


@dataclass(frozen=True)
class CheckResult:
    """Single expectation outcome."""

    name: str
    passed: bool
    detail: str
    observed: Any = None


@dataclass
class ValidationReport:
    """Aggregated validation report."""

    dataset: str
    n_rows: int
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def raise_if_failed(self) -> None:
        if self.passed:
            return
        failed = [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]
        raise ValueError(f"Validation failed for {self.dataset}: " + "; ".join(failed))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "n_rows": self.n_rows,
            "passed": self.passed,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "detail": c.detail,
                    "observed": c.observed,
                }
                for c in self.checks
            ],
        }


def _add(report: ValidationReport, name: str, passed: bool, detail: str, observed: Any = None) -> None:
    report.checks.append(CheckResult(name=name, passed=passed, detail=detail, observed=observed))


def validate_canonical_frame(frame: pd.DataFrame, dataset: str = "canonical") -> ValidationReport:
    """Run schema, completeness, range, and label-balance checks."""
    report = ValidationReport(dataset=dataset, n_rows=int(len(frame)))
    missing = [col for col in CANONICAL_COLUMNS if col not in frame.columns]
    _add(
        report,
        "expect_canonical_columns",
        not missing,
        "all canonical columns present" if not missing else f"missing {missing}",
        missing,
    )
    if missing:
        return report

    _add(report, "expect_non_empty", len(frame) > 0, "row count > 0", int(len(frame)))
    null_counts = frame[list(CANONICAL_COLUMNS)].isna().sum()
    null_total = int(null_counts.sum())
    _add(
        report,
        "expect_no_nulls",
        null_total == 0,
        "no nulls in canonical columns",
        null_counts.to_dict(),
    )

    duplicate_ids = int(frame["tx_id"].duplicated().sum())
    _add(
        report,
        "expect_unique_tx_id",
        duplicate_ids == 0,
        "tx_id is unique",
        duplicate_ids,
    )

    amounts = pd.to_numeric(frame["amount"], errors="coerce")
    invalid_amount = int(((amounts <= 0) | amounts.isna() | (amounts > 1_000_000)).sum())
    _add(
        report,
        "expect_amount_in_range",
        invalid_amount == 0,
        "amount in (0, 1_000_000]",
        invalid_amount,
    )

    labels = set(pd.to_numeric(frame["is_fraud"], errors="coerce").dropna().astype(int).unique())
    _add(
        report,
        "expect_binary_label",
        labels.issubset({0, 1}) and len(labels) >= 1,
        "is_fraud is binary",
        sorted(labels),
    )

    ts = pd.to_datetime(frame["event_ts"], utc=True, errors="coerce")
    invalid_ts = int(ts.isna().sum())
    _add(report, "expect_parseable_timestamps", invalid_ts == 0, "event_ts parses", invalid_ts)
    if invalid_ts == 0 and len(frame) > 1:
        span_hours = float((ts.max() - ts.min()).total_seconds() / 3600.0)
        _add(
            report,
            "expect_temporal_span",
            span_hours >= 1.0,
            "transactions span at least one hour",
            span_hours,
        )

    fraud_rate = float(pd.to_numeric(frame["is_fraud"], errors="coerce").mean())
    _add(
        report,
        "expect_fraud_rate_plausible",
        0.0 <= fraud_rate <= 0.25,
        "fraud prevalence between 0 and 25 percent",
        fraud_rate,
    )

    sample_n = min(25, len(frame))
    sample_errors = 0
    for record in frame.head(sample_n).to_dict(orient="records"):
        try:
            payload = dict(record)
            if isinstance(payload.get("event_ts"), pd.Timestamp):
                payload["event_ts"] = payload["event_ts"].to_pydatetime()
            CanonicalTransaction.model_validate(payload)
        except Exception:
            sample_errors += 1
    _add(
        report,
        "expect_pydantic_sample",
        sample_errors == 0,
        "sample rows satisfy CanonicalTransaction",
        sample_errors,
    )
    return report


def validate_ulb_frame(frame: pd.DataFrame) -> ValidationReport:
    """Validate the ULB Credit Card Fraud file schema."""
    report = ValidationReport(dataset="ulb", n_rows=int(len(frame)))
    required = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]
    missing = [col for col in required if col not in frame.columns]
    _add(report, "expect_ulb_columns", not missing, "ULB columns present", missing)
    if missing:
        return report
    _add(report, "expect_non_empty", len(frame) > 0, "row count > 0", int(len(frame)))
    class_values = set(frame["Class"].dropna().astype(int).unique())
    _add(report, "expect_class_binary", class_values.issubset({0, 1}), "Class in {0,1}", sorted(class_values))
    neg_amount = int((pd.to_numeric(frame["Amount"], errors="coerce") < 0).sum())
    _add(report, "expect_non_negative_amount", neg_amount == 0, "Amount >= 0", neg_amount)
    return report


def validate_ieee_frame(frame: pd.DataFrame) -> ValidationReport:
    """Validate core IEEE-CIS transaction columns."""
    report = ValidationReport(dataset="ieee_cis", n_rows=int(len(frame)))
    required = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"]
    missing = [col for col in required if col not in frame.columns]
    _add(report, "expect_ieee_columns", not missing, "IEEE-CIS columns present", missing)
    if missing:
        return report
    _add(report, "expect_non_empty", len(frame) > 0, "row count > 0", int(len(frame)))
    labels = set(frame["isFraud"].dropna().astype(int).unique())
    _add(report, "expect_isfraud_binary", labels.issubset({0, 1}), "isFraud in {0,1}", sorted(labels))
    bad_amt = int((pd.to_numeric(frame["TransactionAmt"], errors="coerce") <= 0).sum())
    _add(report, "expect_positive_amount", bad_amt == 0, "TransactionAmt > 0", bad_amt)
    dupes = int(frame["TransactionID"].duplicated().sum())
    _add(report, "expect_unique_transaction_id", dupes == 0, "TransactionID unique", dupes)
    return report


def utc_now() -> datetime:
    """Timezone-aware UTC timestamp helper."""
    return datetime.now(timezone.utc)
