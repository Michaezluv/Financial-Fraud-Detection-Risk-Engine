"""Cost-matrix optimizer math."""

from __future__ import annotations

import numpy as np

from evaluation.cost_matrix import CostMatrixOptimizer, expected_cost


def test_expected_cost_matches_formula() -> None:
    y_true = np.array([1, 0, 1, 0])
    y_score = np.array([0.9, 0.8, 0.1, 0.2])
    amounts = np.array([100.0, 40.0, 70.0, 10.0])
    result = expected_cost(y_true, y_score, amounts, threshold=0.5, customer_friction_cost=18.0)
    # TP: first row; FP: second row; FN: third row; TN: fourth row.
    assert result["fn_cost"] == 70.0
    assert result["fp_cost"] == 18.0
    assert result["total_cost"] == 88.0
    assert result["n_fn"] == 1
    assert result["n_fp"] == 1
    assert result["fraud_dollars_prevented"] == 100.0


def test_optimizer_beats_or_matches_half_threshold() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 1, 0, 0])
    y_score = np.array([0.91, 0.42, 0.41, 0.10, 0.08, 0.77, 0.33, 0.05])
    amounts = np.array([500.0, 220.0, 30.0, 25.0, 15.0, 180.0, 40.0, 12.0])
    optimizer = CostMatrixOptimizer(customer_friction_cost=18.0)
    result = optimizer.optimize(y_true, y_score, amounts)
    assert result["optimal_cost"]["total_cost"] <= result["cost_at_0_5"]["total_cost"]
    assert 0.0 <= result["optimal_threshold"] <= 1.0
    # High-value fraud scored 0.42 should pull the threshold below 0.5.
    assert result["optimal_threshold"] <= 0.5
