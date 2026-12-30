"""Unsupervised anomaly detectors and a compact reconstruction autoencoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class MLPReconstructionAutoencoder(BaseEstimator):
    """Sklearn MLP trained to reconstruct its input; anomaly = MSE residual.

    A torch autoencoder is unnecessary for the demo path: this network trains
    quickly on CPU and produces a stable reconstruction error that can be
    ranked against Isolation Forest and LOF scores.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 12, 32),
        max_iter: int = 40,
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> MLPReconstructionAutoencoder:
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(np.asarray(X, dtype=float))
        self.model_ = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=True,
            n_iter_no_change=5,
            validation_fraction=0.1,
        )
        self.model_.fit(scaled, scaled)
        recon = self.model_.predict(scaled)
        errors = np.mean((scaled - recon) ** 2, axis=1)
        self.train_errors_ = np.sort(errors)
        return self

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        scaled = self.scaler_.transform(np.asarray(X, dtype=float))
        recon = self.model_.predict(scaled)
        return np.mean((scaled - recon) ** 2, axis=1)

    def score_01(self, X: np.ndarray) -> np.ndarray:
        errors = self.reconstruction_error(X)
        return empirical_cdf(errors, self.train_errors_)


def empirical_cdf(values: np.ndarray, reference_sorted: np.ndarray) -> np.ndarray:
    """Map raw scores onto [0, 1] using the training empirical CDF."""
    values = np.asarray(values, dtype=float)
    ref = np.asarray(reference_sorted, dtype=float)
    if ref.size == 0:
        return np.zeros_like(values)
    ranks = np.searchsorted(ref, values, side="right")
    return np.clip(ranks / float(ref.size), 0.0, 1.0)


@dataclass
class AnomalyEnsemble:
    """Isolation Forest + LOF + reconstruction error, combined by rank average."""

    random_state: int = 42
    contamination: float = 0.01

    def fit(self, X: np.ndarray) -> AnomalyEnsemble:
        matrix = np.asarray(X, dtype=float)
        self.iforest_ = IsolationForest(
            n_estimators=120,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.iforest_.fit(matrix)
        if_raw = -self.iforest_.score_samples(matrix)
        self.if_ref_ = np.sort(if_raw)

        n_neighbors = int(min(35, max(5, matrix.shape[0] - 1)))
        self.lof_ = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            novelty=True,
            contamination=self.contamination,
        )
        self.lof_.fit(matrix)
        lof_raw = -self.lof_.score_samples(matrix)
        self.lof_ref_ = np.sort(lof_raw)

        self.autoencoder_ = MLPReconstructionAutoencoder(random_state=self.random_state)
        self.autoencoder_.fit(matrix)
        return self

    def score_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        matrix = np.asarray(X, dtype=float)
        if_score = empirical_cdf(-self.iforest_.score_samples(matrix), self.if_ref_)
        lof_score = empirical_cdf(-self.lof_.score_samples(matrix), self.lof_ref_)
        ae_score = self.autoencoder_.score_01(matrix)
        combined = (if_score + lof_score + ae_score) / 3.0
        return {
            "isolation_forest": if_score,
            "lof": lof_score,
            "autoencoder": ae_score,
            "anomaly": combined,
        }

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.score_components(X)["anomaly"]
