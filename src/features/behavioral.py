"""Leakage-free behavioral aggregation fit exclusively on training rows."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class SmoothedRiskEncoder(BaseEstimator, TransformerMixin):
    """Empirical-Bayes fraud rate encoder for high-cardinality-safe categories.

    Rates are estimated on the training fold only. Unseen categories receive
    the training prior. Labels from validation or test rows never enter the
    mapping, which is the usual target-encoding leakage failure mode.
    """

    def __init__(self, columns: tuple[str, ...] | list[str], smoothing: float = 20.0) -> None:
        self.columns = list(columns)
        self.smoothing = float(smoothing)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> SmoothedRiskEncoder:
        if y is None:
            raise ValueError("SmoothedRiskEncoder requires labels at fit time")
        labels = pd.Series(y).astype(float).reset_index(drop=True)
        frame = X.reset_index(drop=True)
        self.prior_ = float(labels.mean()) if len(labels) else 0.0
        self.maps_: dict[str, dict[str, float]] = {}
        for column in self.columns:
            grouped = (
                pd.DataFrame({"key": frame[column].astype(str), "y": labels})
                .groupby("key", dropna=False)["y"]
                .agg(["sum", "count"])
            )
            rates = (grouped["sum"] + self.smoothing * self.prior_) / (
                grouped["count"] + self.smoothing
            )
            self.maps_[column] = rates.to_dict()
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        for column in self.columns:
            mapping = self.maps_[column]
            encoded = frame[column].astype(str).map(mapping).fillna(self.prior_)
            frame[f"{column.split('_')[0]}_risk" if column != "merchant_category" else "merchant_risk"] = encoded
            if column == "channel":
                frame["channel_risk"] = encoded
            elif column == "country":
                frame["country_risk"] = encoded
            elif column == "merchant_category":
                frame["merchant_risk"] = encoded
        return frame
