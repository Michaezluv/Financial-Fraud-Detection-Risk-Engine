"""Measure POST /predict latency on the trained demo model after warmup."""

from __future__ import annotations

import json
import time
from statistics import mean
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from config import get_settings


def _percentile(samples: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(samples, dtype=float), q))


def measure(n_requests: int = 200) -> dict[str, Any]:
    """Warm the in-process API and record actual /predict latencies."""
    settings = get_settings()
    payload = {
        "user_id": "user_0001",
        "amount": 86.4,
        "merchant_category": "electronics",
        "channel": "ecom",
        "country": "US",
        "device_id": "dev_latency",
    }
    latencies: list[float] = []
    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        for i in range(settings.api_warmup_requests):
            body = dict(payload)
            body["tx_id"] = f"lat_warm_{i}"
            response = client.post("/predict", json=body)
            response.raise_for_status()
        for i in range(n_requests):
            body = dict(payload)
            body["tx_id"] = f"lat_meas_{i}"
            started = time.perf_counter()
            response = client.post("/predict", json=body)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            response.raise_for_status()
            latencies.append(elapsed_ms)
    result = {
        "n": n_requests,
        "warmup": settings.api_warmup_requests,
        "mean_ms": float(mean(latencies)),
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "p99_ms": _percentile(latencies, 0.99),
        "max_ms": float(max(latencies)),
        "target_p95_ms": settings.latency_target_p95_ms,
        "meets_target": _percentile(latencies, 0.95) < settings.latency_target_p95_ms,
        "note": "Measured in-process with FastAPI TestClient after warmup on POST /predict. SHAP explanations are served by GET /explain/{tx_id}.",
    }
    settings.latency_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    result = measure()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
