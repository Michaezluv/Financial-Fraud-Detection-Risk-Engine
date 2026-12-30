"""Cost-matrix threshold optimizer for authorization decisions.

Expected loss is

    Cost = FN * Transaction_Amount + FP * Customer_Friction_Cost

A 0.5 probability cutoff is not the economic optimum: missing a high-value
fraud is usually far more expensive than stepping up a legitimate customer,
but blocking too much legitimate volume destroys authorization yield. The
optimizer searches candidate thresholds on a validation set and selects the
cutoff that minimizes expected loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def expected_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    customer_friction_cost: float,
) -> dict[str, float]:
    """Compute realized cost at a single threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    amounts = np.asarray(amounts).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    tp_mask = (y_true == 1) & (y_pred == 1)
    fn_cost = float(amounts[fn_mask].sum())
    fp_cost = float(fp_mask.sum() * customer_friction_cost)
    prevented = float(amounts[tp_mask].sum())
    return {
        "threshold": float(threshold),
        "fn_cost": fn_cost,
        "fp_cost": fp_cost,
        "total_cost": fn_cost + fp_cost,
        "fraud_dollars_prevented": prevented,
        "blocked_legitimate_volume": float(amounts[fp_mask].sum()),
        "n_fn": int(fn_mask.sum()),
        "n_fp": int(fp_mask.sum()),
        "n_tp": int(tp_mask.sum()),
    }


@dataclass
class CostMatrixOptimizer:
    """Select the score threshold that minimizes expected monetary loss."""

    customer_friction_cost: float = 18.0
    n_thresholds: int = 201

    def candidate_thresholds(self, y_score: np.ndarray) -> np.ndarray:
        scores = np.asarray(y_score, dtype=float)
        if scores.size == 0:
            return np.array([0.5])
        quantiles = np.quantile(scores, np.linspace(0.0, 1.0, self.n_thresholds))
        grid = np.unique(np.clip(np.concatenate([quantiles, np.linspace(0.01, 0.99, 99)]), 0.0, 1.0))
        return grid

    def optimize(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        amounts: np.ndarray,
    ) -> dict[str, Any]:
        """Return the minimum-cost threshold and the full search curve."""
        curve: list[dict[str, float]] = []
        best: dict[str, float] | None = None
        for threshold in self.candidate_thresholds(y_score):
            row = expected_cost(
                y_true,
                y_score,
                amounts,
                float(threshold),
                self.customer_friction_cost,
            )
            curve.append(row)
            if best is None or row["total_cost"] < best["total_cost"] - 1e-12:
                best = row
            elif best is not None and abs(row["total_cost"] - best["total_cost"]) <= 1e-12:
                # Tie-break toward fewer customer friction events.
                if row["n_fp"] < best["n_fp"]:
                    best = row
        assert best is not None
        default = expected_cost(
            y_true, y_score, amounts, 0.5, self.customer_friction_cost
        )
        return {
            "optimal_threshold": float(best["threshold"]),
            "optimal_cost": best,
            "cost_at_0_5": default,
            "savings_vs_0_5": float(default["total_cost"] - best["total_cost"]),
            "customer_friction_cost": float(self.customer_friction_cost),
            "curve": curve,
            "objective": "FN * Transaction_Amount + FP * Customer_Friction_Cost",
        }
