"""Data ingest, validation, warehouse, and synthetic stream generation."""

from data.ingest import run_ingest
from data.synthetic import generate_synthetic_transactions, iter_realtime_stream

__all__ = [
    "run_ingest",
    "generate_synthetic_transactions",
    "iter_realtime_stream",
]
