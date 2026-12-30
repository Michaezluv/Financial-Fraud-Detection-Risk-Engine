"""Dashboard telemetry: PSI drift, cost curves, and KPI rollups."""

from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, buckets: int = 10
) -> float:
    """Compute PSI between a reference score distribution and a current sample."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.size == 0 or actual.size == 0:
        return 0.0
    edges = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts = np.histogram(expected, bins=edges)[0].astype(float)
    act_counts = np.histogram(actual, bins=edges)[0].astype(float)
    exp_pct = np.clip(exp_counts / exp_counts.sum(), 1e-6, 1.0)
    act_pct = np.clip(act_counts / act_counts.sum(), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def kpi_summary(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Roll up fraud dollars, FPR, and queue size at a hybrid-score threshold."""
    flagged = frame["hybrid_score"] >= threshold
    fraud = frame["is_fraud"] == 1
    legit = frame["is_fraud"] == 0
    tp = flagged & fraud
    fp = flagged & legit
    fn = (~flagged) & fraud
    tn = (~flagged) & legit
    fpr = float(fp.sum() / max(int(legit.sum()), 1))
    return {
        "fraud_prevented_dollars": float(frame.loc[tp, "amount"].sum()),
        "fraud_missed_dollars": float(frame.loc[fn, "amount"].sum()),
        "blocked_legitimate_volume": float(frame.loc[fp, "amount"].sum()),
        "fpr": fpr,
        "alert_queue": int(flagged.sum()),
        "true_positives": int(tp.sum()),
        "false_positives": int(fp.sum()),
        "true_negatives": int(tn.sum()),
        "false_negatives": int(fn.sum()),
        "n": int(len(frame)),
    }


def threshold_curve(frame: pd.DataFrame, friction: float) -> pd.DataFrame:
    """Sweep thresholds and record saved fraud dollars versus blocked legitimate volume."""
    rows = []
    for threshold in np.linspace(0.05, 0.95, 37):
        kpis = kpi_summary(frame, float(threshold))
        cost = kpis["fraud_missed_dollars"] + kpis["false_positives"] * friction
        rows.append(
            {
                "threshold": float(threshold),
                "saved_fraud_dollars": kpis["fraud_prevented_dollars"],
                "blocked_legitimate_volume": kpis["blocked_legitimate_volume"],
                "expected_cost": cost,
                "fpr": kpis["fpr"],
                "alert_queue": kpis["alert_queue"],
            }
        )
    return pd.DataFrame(rows)
