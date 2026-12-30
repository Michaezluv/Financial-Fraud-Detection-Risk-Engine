"""Map calibrated probability and anomaly score onto a 0-1000 risk score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from config import Settings, get_settings


DecisionTier = Literal["APPROVE", "STEP_UP_2FA", "MANUAL_REVIEW", "AUTO_BLOCK"]


@dataclass(frozen=True)
class RiskDecision:
    """Authorization decision produced by the risk engine."""

    risk_score: int
    decision: DecisionTier
    probability: float
    anomaly_score: float
    hybrid_score: float


class RiskScorer:
    """Blend supervised probability and anomaly evidence into decision tiers.

    Score construction:
        hybrid = w_s * P(fraud) + w_a * anomaly
        risk_score = round(1000 * hybrid)

    Tiers are monotone in the score so that operations, the API, and the
    dashboard share one policy. The cost-matrix optimizer still owns the
    economic probability threshold used in offline evaluation; the tier map
    is the live authorization policy.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def score(self, probability: float, anomaly_score: float) -> RiskDecision:
        probability = float(min(max(probability, 0.0), 1.0))
        anomaly_score = float(min(max(anomaly_score, 0.0), 1.0))
        hybrid = (
            self.settings.supervised_weight * probability
            + self.settings.anomaly_weight * anomaly_score
        )
        hybrid = float(min(max(hybrid, 0.0), 1.0))
        risk_score = int(round(1000.0 * hybrid))
        decision = self.tier_for(risk_score)
        return RiskDecision(
            risk_score=risk_score,
            decision=decision,
            probability=probability,
            anomaly_score=anomaly_score,
            hybrid_score=hybrid,
        )

    def tier_for(self, risk_score: int) -> DecisionTier:
        if risk_score <= self.settings.risk_approve_max:
            return "APPROVE"
        if risk_score <= self.settings.risk_step_up_max:
            return "STEP_UP_2FA"
        if risk_score <= self.settings.risk_manual_max:
            return "MANUAL_REVIEW"
        return "AUTO_BLOCK"
