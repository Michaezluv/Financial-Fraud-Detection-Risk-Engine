"""Sklearn feature pipeline: cyclic time, risk encodings, scaling, one-hot."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import Settings, get_settings
from features.behavioral import SmoothedRiskEncoder
from features.time_features import CyclicTimeEncoder


class FramePreparer(BaseEstimator, TransformerMixin):
    """Apply time encodings and training-only risk maps, then select model columns."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.time_encoder = CyclicTimeEncoder()
        self.risk_encoder = SmoothedRiskEncoder(
            columns=("merchant_category", "channel", "country"),
            smoothing=25.0,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FramePreparer:
        timed = self.time_encoder.fit(X, y).transform(X)
        self.risk_encoder.fit(timed, y)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        timed = self.time_encoder.transform(X)
        encoded = self.risk_encoder.transform(timed)
        numeric = list(self.settings.numeric_features)
        categorical = list(self.settings.categorical_features)
        missing = [c for c in numeric + categorical if c not in encoded.columns]
        if missing:
            raise KeyError(f"Feature frame missing columns: {missing}")
        out = encoded[numeric + categorical].copy()
        for column in numeric:
            out[column] = pd.to_numeric(out[column], errors="coerce")
        return out


class FraudFeaturePipeline(BaseEstimator, TransformerMixin):
    """End-to-end, leakage-aware feature pipeline.

    ``fit`` must be called on training rows only. The internal scaler, imputer,
    one-hot encoder, and smoothed risk maps store training statistics and are
    reused unchanged at validation, test, and serving time.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _build(self) -> Pipeline:
        numeric = list(self.settings.numeric_features)
        categorical = list(self.settings.categorical_features)
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "onehot",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
        )
        return Pipeline(
            steps=[
                ("prepare", FramePreparer(self.settings)),
                ("preprocess", preprocessor),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> FraudFeaturePipeline:
        self.pipeline_ = self._build()
        self.pipeline_.fit(X, y)
        self.feature_names_ = self._feature_names()
        self.n_features_in_ = X.shape[1]
        scaler: StandardScaler = (
            self.pipeline_.named_steps["preprocess"].named_transformers_["num"].named_steps["scaler"]
        )
        self.scaler_mean_ = scaler.mean_.copy()
        self.scaler_scale_ = scaler.scale_.copy()
        risk: SmoothedRiskEncoder = self.pipeline_.named_steps["prepare"].risk_encoder
        self.risk_prior_ = risk.prior_
        self.risk_maps_ = risk.maps_
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("FraudFeaturePipeline must be fit before transform")
        matrix = self.pipeline_.transform(X)
        return np.asarray(matrix, dtype=np.float64)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def _feature_names(self) -> list[str]:
        preprocess: ColumnTransformer = self.pipeline_.named_steps["preprocess"]
        names = list(preprocess.get_feature_names_out())
        return [name.replace("num__", "").replace("cat__", "") for name in names]

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray(self.feature_names_)


def build_feature_pipeline(settings: Settings | None = None) -> FraudFeaturePipeline:
    """Factory used by training, tests, and the serving bundle."""
    return FraudFeaturePipeline(settings=settings or get_settings())
