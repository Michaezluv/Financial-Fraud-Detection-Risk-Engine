"""Serializable serving bundle loaded by the API and dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import Settings, get_settings
from explainability.shap_explainer import FraudExplainer
from features.pipeline import FraudFeaturePipeline
from models.hybrid import HybridFraudModel
from risk_engine.scorer import RiskScorer


@dataclass
class ModelBundle:
    """All artifacts required to score and explain a transaction."""

    feature_pipeline: FraudFeaturePipeline
    hybrid: HybridFraudModel
    feature_names: list[str]
    metrics: dict[str, Any]
    background: np.ndarray
    optimal_threshold: float
    source: str

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.feature_pipeline.transform(frame)

    def score_frame(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        matrix = self.transform(frame)
        return self.hybrid.score_matrix(matrix)

    def explainer(self) -> FraudExplainer:
        return FraudExplainer(
            model=self.hybrid.supervised_model,
            feature_names=self.feature_names,
            background=self.background,
        )


def save_bundle(bundle: ModelBundle, settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    cfg.ensure_directories()
    joblib.dump(bundle, cfg.model_path)


def load_bundle(settings: Settings | None = None) -> ModelBundle:
    cfg = settings or get_settings()
    if not cfg.model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {cfg.model_path}. Run `make train` first."
        )
    bundle = joblib.load(cfg.model_path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Loaded artifact is not a ModelBundle")
    return bundle


def decide(bundle: ModelBundle, probability: float, anomaly: float) -> Any:
    return RiskScorer().score(probability, anomaly)
