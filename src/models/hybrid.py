"""Hybrid supervised + anomaly model with probability calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from models.anomaly import AnomalyEnsemble


@dataclass
class HybridFraudModel:
    """Combine a calibrated supervised probability with an anomaly rank score."""

    supervised_model: Any
    anomaly: AnomalyEnsemble
    supervised_weight: float = 0.78
    anomaly_weight: float = 0.22
    model_name: str = "xgboost"
    calibrator: IsotonicRegression | None = field(default=None, repr=False)

    def fit_calibrator(self, X: np.ndarray, y: np.ndarray) -> HybridFraudModel:
        raw = self.supervised_model.predict_proba(X)[:, 1]
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.calibrator.fit(raw, np.asarray(y).astype(int))
        return self

    def supervised_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.supervised_model.predict_proba(np.asarray(X, dtype=float))[:, 1]
        if self.calibrator is None:
            return raw
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)

    def score_matrix(self, X: np.ndarray) -> dict[str, np.ndarray]:
        proba = self.supervised_proba(X)
        anomaly = self.anomaly.score(X)
        hybrid = np.clip(
            self.supervised_weight * proba + self.anomaly_weight * anomaly,
            0.0,
            1.0,
        )
        return {"probability": proba, "anomaly": anomaly, "hybrid": hybrid}

    def predict_hybrid(self, X: np.ndarray) -> np.ndarray:
        return self.score_matrix(X)["hybrid"]
