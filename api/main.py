"""FastAPI application for real-time fraud scoring."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.logging_utils import configure_logging
from api.service import ScoringService
from config import get_settings
from data.schemas import BatchScoreRequest, PredictRequest

SETTINGS = get_settings()
LOGGER = configure_logging(SETTINGS.log_level)
SERVICE: ScoringService | None = None


def get_service() -> ScoringService:
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="Scoring service is not initialized")
    return SERVICE


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global SERVICE
    SERVICE = ScoringService(SETTINGS)
    SERVICE.warmup()
    LOGGER.info("scoring service ready", extra={"endpoint": "startup"})
    yield
    SERVICE = None


app = FastAPI(
    title=SETTINGS.app_name,
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def latency_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        if SERVICE is not None:
            SERVICE.store.record_error(request.url.path)
        LOGGER.exception("request failed", extra={"endpoint": request.url.path})
        raise
    latency_ms = (time.perf_counter() - started) * 1000.0
    if SERVICE is not None and request.url.path not in {"/metrics", "/health"}:
        SERVICE.store.record_latency(request.url.path, latency_ms)
    LOGGER.info(
        "request complete",
        extra={
            "endpoint": request.url.path,
            "latency_ms": round(latency_ms, 3),
            "status_code": getattr(response, "status_code", 0),
        },
    )
    response.headers["X-Latency-Ms"] = f"{latency_ms:.3f}"
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    ready = SERVICE is not None
    payload = {
        "status": "ok" if ready else "starting",
        "model_loaded": ready,
        "app": SETTINGS.app_name,
        "environment": SETTINGS.environment,
    }
    if ready and SERVICE is not None:
        payload["serving_model"] = SERVICE.bundle.hybrid.model_name
        payload["source"] = SERVICE.bundle.source
    return payload


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    service = get_service()
    trained = service.bundle.metrics.get("test_metrics", {})
    latency = service.store.latency_summary()
    predict_latency = latency.get("endpoints", {}).get("/predict", {})
    return {
        "model": {
            "serving_model": service.bundle.hybrid.model_name,
            "optimal_threshold": service.bundle.optimal_threshold,
            "pr_auc": trained.get("pr_auc"),
            "precision": trained.get("precision"),
            "recall": trained.get("recall"),
            "f1": trained.get("f1"),
            "fpr": trained.get("fpr"),
            "accuracy": trained.get("accuracy"),
            "accuracy_misleading_note": trained.get("accuracy_misleading_note"),
        },
        "latency": latency,
        "predict_p95_ms": predict_latency.get("p95_ms"),
        "latency_target_p95_ms": SETTINGS.latency_target_p95_ms,
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    service = get_service()
    return service.score_one(request.model_dump(), explain=False)


@app.post("/batch-score")
def batch_score(request: BatchScoreRequest) -> dict[str, Any]:
    service = get_service()
    scored = service.score_batch([item.model_dump() for item in request.transactions])
    return {"n": len(scored), "results": scored}


@app.get("/explain/{tx_id}")
def explain(tx_id: str) -> dict[str, Any]:
    service = get_service()
    try:
        return service.explain(tx_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown tx_id {tx_id}") from exc


@app.exception_handler(Exception)
async def unhandled_error(_request: Request, exc: Exception) -> JSONResponse:
    LOGGER.exception("unhandled error")
    return JSONResponse(status_code=500, content={"detail": str(exc)})
