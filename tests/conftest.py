"""Shared fixtures: ensure a trained demo bundle exists before API tests."""

from __future__ import annotations

import os

import pytest

from config import get_settings


def pytest_configure() -> None:
    os.environ.setdefault("FRAUD_OPTUNA_TRIALS", "4")
    os.environ.setdefault("FRAUD_OPTUNA_TIMEOUT_SEC", "40")
    os.environ.setdefault("FRAUD_MAX_OPTUNA_ROWS", "4000")
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def trained_artifacts() -> None:
    settings = get_settings()
    if settings.model_path.exists() and settings.scored_sample_path.exists():
        return
    from train import train

    train()
