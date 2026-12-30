"""API contract tests for health, scoring, batch, explain, and metrics."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_api_contracts(trained_artifacts: None) -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        payload = {
            "tx_id": "contract_tx_1",
            "user_id": "user_0001",
            "amount": 128.5,
            "merchant_category": "electronics",
            "channel": "ecom",
            "country": "US",
            "device_id": "dev_contract",
        }
        predict = client.post("/predict", json=payload)
        assert predict.status_code == 200
        scored = predict.json()
        for key in (
            "tx_id",
            "fraud_probability",
            "anomaly_score",
            "hybrid_score",
            "risk_score",
            "decision",
        ):
            assert key in scored
        assert scored["decision"] in {"APPROVE", "STEP_UP_2FA", "MANUAL_REVIEW", "AUTO_BLOCK"}
        assert 0 <= scored["risk_score"] <= 1000

        batch = client.post("/batch-score", json={"transactions": [payload, {**payload, "tx_id": "contract_tx_2"}]})
        assert batch.status_code == 200
        assert batch.json()["n"] == 2

        explain = client.get("/explain/contract_tx_1")
        assert explain.status_code == 200
        explained = explain.json()
        assert len(explained["drivers"]) == 3
        assert "narrative" in explained["drivers"][0]

        missing = client.get("/explain/does-not-exist")
        assert missing.status_code == 404

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        metric_body = metrics.json()
        assert "latency" in metric_body
        assert "model" in metric_body

        bad = client.post("/predict", json={"user_id": "x", "amount": -5})
        assert bad.status_code == 422
