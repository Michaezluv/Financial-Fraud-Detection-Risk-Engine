"""Scoring service that owns model state, history, and explanations."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config import Settings, get_settings
from data.warehouse import ServingStore, Warehouse
from features.online import compute_online_features, features_to_frame
from models.bundle import ModelBundle, load_bundle
from risk_engine.scorer import RiskScorer


class ScoringService:
    """Load artifacts once and score online authorizations with PIT history."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.bundle: ModelBundle = load_bundle(self.settings)
        self.store = ServingStore(self.settings)
        self.scorer = RiskScorer(self.settings)
        self.explainer = self.bundle.explainer()
        try:
            self.history = Warehouse(self.settings).read_transactions()
        except Exception:
            self.history = pd.DataFrame()
        self._history_by_user: dict[str, pd.DataFrame] = {}
        if not self.history.empty:
            for user_id, group in self.history.groupby("user_id"):
                self._history_by_user[str(user_id)] = group.copy()

    def _user_history(self, user_id: str) -> pd.DataFrame:
        base = self._history_by_user.get(user_id, pd.DataFrame())
        return self.store.history_for_user(user_id, base)

    def _normalize_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = dict(payload)
        record["tx_id"] = record.get("tx_id") or f"api_{uuid.uuid4().hex[:16]}"
        if record.get("event_ts") is None:
            record["event_ts"] = datetime.now(timezone.utc)
        record["country"] = str(record.get("country", "US")).upper()
        record.setdefault("merchant_category", "grocery")
        record.setdefault("channel", "ecom")
        record.setdefault("device_id", "unknown-device")
        record.setdefault("is_fraud", 0)
        record.setdefault("source", "api")
        return record

    def score_one(self, payload: dict[str, Any], explain: bool = False) -> dict[str, Any]:
        record = self._normalize_request(payload)
        history = self._user_history(str(record["user_id"]))
        features = compute_online_features(record, history)
        frame = features_to_frame([features])
        matrix = self.bundle.transform(frame)
        scores = self.bundle.hybrid.score_matrix(matrix)
        probability = float(scores["probability"][0])
        anomaly = float(scores["anomaly"][0])
        decision = self.scorer.score(probability, anomaly)
        drivers: list[dict[str, Any]] = []
        explanation: dict[str, Any] | None = None
        if explain:
            explanation = self.explainer.explain_row(matrix[0], top_k=3)
            drivers = explanation["drivers"]
        result = {
            "tx_id": record["tx_id"],
            "user_id": record["user_id"],
            "event_ts": pd.Timestamp(record["event_ts"]).isoformat(),
            "amount": float(record["amount"]),
            "merchant_category": record["merchant_category"],
            "channel": record["channel"],
            "country": record["country"],
            "device_id": record["device_id"],
            "fraud_probability": probability,
            "anomaly_score": anomaly,
            "hybrid_score": float(decision.hybrid_score),
            "risk_score": int(decision.risk_score),
            "decision": decision.decision,
            "optimal_threshold": float(self.bundle.optimal_threshold),
            "drivers": drivers,
            "features": {k: features[k] for k in self.settings.numeric_features if k in features},
        }
        self.store.upsert_score(result)
        live_row = pd.DataFrame(
            [
                {
                    "tx_id": record["tx_id"],
                    "user_id": record["user_id"],
                    "event_ts": pd.Timestamp(record["event_ts"]),
                    "amount": float(record["amount"]),
                    "merchant_category": record["merchant_category"],
                    "channel": record["channel"],
                    "country": record["country"],
                    "device_id": record["device_id"],
                }
            ]
        )
        current = self._history_by_user.get(str(record["user_id"]), pd.DataFrame())
        self._history_by_user[str(record["user_id"])] = pd.concat([current, live_row], ignore_index=True)
        if explanation is not None:
            result["explanation"] = explanation
        return result

    def score_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.score_one(item, explain=False) for item in payloads]

    def explain(self, tx_id: str) -> dict[str, Any]:
        stored = self.store.get_score(tx_id)
        if stored is None:
            raise KeyError(tx_id)
        history = self._user_history(str(stored["user_id"]))
        features = compute_online_features(
            {
                "tx_id": stored["tx_id"],
                "user_id": stored["user_id"],
                "event_ts": stored["event_ts"],
                "amount": stored["amount"],
                "merchant_category": stored.get("merchant_category") or "grocery",
                "channel": stored.get("channel") or "ecom",
                "country": stored.get("country") or "US",
                "device_id": stored.get("device_id") or "unknown-device",
            },
            history,
        )
        frame = features_to_frame([features])
        matrix = self.bundle.transform(frame)
        explanation = self.explainer.explain_row(matrix[0], top_k=3)
        stored["drivers"] = explanation["drivers"]
        stored["explanation"] = explanation
        self.store.upsert_score(stored)
        return {
            "tx_id": tx_id,
            "risk_score": stored["risk_score"],
            "decision": stored["decision"],
            "drivers": explanation["drivers"],
            "shap_values": explanation["shap_values"],
            "feature_names": explanation["feature_names"],
            "base_value": explanation["base_value"],
        }

    def warmup(self, n: int | None = None) -> None:
        count = int(n or self.settings.api_warmup_requests)
        if self.history.empty:
            sample_user = "user_0000"
            amount = 42.0
        else:
            row = self.history.iloc[0]
            sample_user = str(row["user_id"])
            amount = float(row["amount"])
        for i in range(count):
            self.score_one(
                {
                    "tx_id": f"warmup_{i:04d}",
                    "user_id": sample_user,
                    "amount": amount,
                    "merchant_category": "grocery",
                    "channel": "ecom",
                    "country": "US",
                    "device_id": "warmup-device",
                },
                explain=False,
            )
