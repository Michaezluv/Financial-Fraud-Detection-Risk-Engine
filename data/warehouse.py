"""DuckDB analytical warehouse and SQLite serving store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from config import Settings, get_settings


class Warehouse:
    """DuckDB warehouse for labeled transactions and point-in-time features."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.path = self.settings.duckdb_path

    def connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.path))

    def write_transactions(self, frame: pd.DataFrame) -> None:
        """Replace the canonical transactions table."""
        payload = frame.copy()
        payload["event_ts"] = pd.to_datetime(payload["event_ts"], utc=True)
        with self.connect() as con:
            con.execute("DROP TABLE IF EXISTS transactions")
            con.register("transactions_df", payload)
            con.execute("CREATE TABLE transactions AS SELECT * FROM transactions_df")
            con.execute("CREATE INDEX IF NOT EXISTS idx_tx_user_ts ON transactions(user_id, event_ts)")
            con.unregister("transactions_df")

    def read_transactions(self) -> pd.DataFrame:
        with self.connect() as con:
            frame = con.execute(
                "SELECT * FROM transactions ORDER BY event_ts, tx_id"
            ).df()
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
        return frame

    def compute_point_in_time_features(self, sql_path: Path | None = None) -> pd.DataFrame:
        """Execute analytical SQL that uses only history strictly before each row."""
        path = sql_path or (self.settings.sql_dir / "point_in_time_features.sql")
        sql = path.read_text(encoding="utf-8")
        with self.connect() as con:
            con.execute(sql)
            frame = con.execute(
                "SELECT * FROM pit_features ORDER BY event_ts, tx_id"
            ).df()
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
        return frame

    def read_features(self) -> pd.DataFrame:
        with self.connect() as con:
            exists = con.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'pit_features'"
            ).fetchone()
            if not exists or int(exists[0]) == 0:
                raise FileNotFoundError("pit_features has not been materialized")
            frame = con.execute("SELECT * FROM pit_features ORDER BY event_ts, tx_id").df()
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
        return frame


class ServingStore:
    """SQLite store for scored transactions, explanations, and API telemetry."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.path = self.settings.sqlite_path
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scored_transactions (
                    tx_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    event_ts TEXT NOT NULL,
                    amount REAL NOT NULL,
                    merchant_category TEXT,
                    channel TEXT,
                    country TEXT,
                    device_id TEXT,
                    fraud_probability REAL,
                    anomaly_score REAL,
                    hybrid_score REAL,
                    risk_score INTEGER,
                    decision TEXT,
                    drivers_json TEXT,
                    features_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS latency_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    endpoint TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS request_counters (
                    endpoint TEXT PRIMARY KEY,
                    n_requests INTEGER NOT NULL DEFAULT 0,
                    n_errors INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    def upsert_score(self, record: dict[str, Any]) -> None:
        payload = dict(record)
        payload["drivers_json"] = json.dumps(payload.pop("drivers", []), default=str)
        payload["features_json"] = json.dumps(payload.pop("features", {}), default=str)
        columns = [
            "tx_id",
            "user_id",
            "event_ts",
            "amount",
            "merchant_category",
            "channel",
            "country",
            "device_id",
            "fraud_probability",
            "anomaly_score",
            "hybrid_score",
            "risk_score",
            "decision",
            "drivers_json",
            "features_json",
        ]
        values = [payload.get(col) for col in columns]
        placeholders = ",".join(["?"] * len(columns))
        assignments = ",".join([f"{col}=excluded.{col}" for col in columns if col != "tx_id"])
        sql = (
            f"INSERT INTO scored_transactions ({','.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(tx_id) DO UPDATE SET {assignments}"
        )
        with self._connect() as conn:
            conn.execute(sql, values)

    def get_score(self, tx_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scored_transactions WHERE tx_id = ?", (tx_id,)
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["drivers"] = json.loads(data.pop("drivers_json") or "[]")
        data["features"] = json.loads(data.pop("features_json") or "{}")
        return data

    def recent_scores(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scored_transactions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data["drivers"] = json.loads(data.pop("drivers_json") or "[]")
            data["features"] = json.loads(data.pop("features_json") or "{}")
            out.append(data)
        return out

    def record_latency(self, endpoint: str, latency_ms: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO latency_samples (endpoint, latency_ms) VALUES (?, ?)",
                (endpoint, float(latency_ms)),
            )
            conn.execute(
                """
                INSERT INTO request_counters (endpoint, n_requests, n_errors)
                VALUES (?, 1, 0)
                ON CONFLICT(endpoint) DO UPDATE SET n_requests = n_requests + 1
                """,
                (endpoint,),
            )

    def record_error(self, endpoint: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_counters (endpoint, n_requests, n_errors)
                VALUES (?, 0, 1)
                ON CONFLICT(endpoint) DO UPDATE SET n_errors = n_errors + 1
                """,
                (endpoint,),
            )

    def latency_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT endpoint, latency_ms FROM latency_samples"
            ).fetchall()
            counters = conn.execute("SELECT * FROM request_counters").fetchall()
        by_endpoint: dict[str, list[float]] = {}
        for row in rows:
            by_endpoint.setdefault(row["endpoint"], []).append(float(row["latency_ms"]))
        summary: dict[str, Any] = {"endpoints": {}, "counters": [dict(c) for c in counters]}
        for endpoint, samples in by_endpoint.items():
            series = pd.Series(samples, dtype="float64")
            summary["endpoints"][endpoint] = {
                "n": int(series.size),
                "p50_ms": float(series.quantile(0.50)),
                "p95_ms": float(series.quantile(0.95)),
                "p99_ms": float(series.quantile(0.99)),
                "mean_ms": float(series.mean()),
            }
        return summary

    def history_for_user(self, user_id: str, warehouse_frame: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return prior warehouse history plus previously scored live transactions."""
        live = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tx_id, user_id, event_ts, amount, merchant_category, channel, country, device_id
                FROM scored_transactions WHERE user_id = ?
                """,
                (user_id,),
            ).fetchall()
            live = [dict(r) for r in rows]
        frames: list[pd.DataFrame] = []
        if warehouse_frame is not None and not warehouse_frame.empty:
            frames.append(warehouse_frame.loc[warehouse_frame["user_id"] == user_id].copy())
        if live:
            live_df = pd.DataFrame(live)
            live_df["event_ts"] = pd.to_datetime(live_df["event_ts"], utc=True)
            frames.append(live_df)
        if not frames:
            return pd.DataFrame(
                columns=["tx_id", "user_id", "event_ts", "amount", "merchant_category", "channel", "country", "device_id"]
            )
        merged = pd.concat(frames, ignore_index=True)
        merged["event_ts"] = pd.to_datetime(merged["event_ts"], utc=True)
        return merged.drop_duplicates(subset=["tx_id"]).sort_values(["event_ts", "tx_id"])
