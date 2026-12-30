"""Cyclic and calendar encodings for transaction timestamps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CyclicTimeEncoder(BaseEstimator, TransformerMixin):
    """Encode hour-of-day and day-of-week as sine/cosine pairs.

    The transformer is deterministic and does not estimate parameters from
    labels. It still participates in the sklearn pipeline so that training and
    serving share one transform path.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CyclicTimeEncoder:
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else 0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        ts = pd.to_datetime(frame["event_ts"], utc=True)
        hour = ts.dt.hour.astype(float)
        dow = ts.dt.dayofweek.astype(float)
        frame["hour_of_day"] = hour
        frame["day_of_week"] = dow
        frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        frame["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        frame["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        frame["is_weekend"] = (dow >= 5).astype(int)
        frame["is_night"] = ((hour < 6) | (hour >= 22)).astype(int)
        frame["log_amount"] = np.log1p(frame["amount"].astype(float))
        return frame
