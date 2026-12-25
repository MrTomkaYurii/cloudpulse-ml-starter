"""Prediction logging repository for Neon PostgreSQL / SQLite (supports drift & A/B analytics)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from loguru import logger
from sqlalchemy import create_engine, text

from cloudpulse.db_url import resolve_database_url

PREDICTION_LOGS_DDL = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    client_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    is_shadow INTEGER NOT NULL DEFAULT 0,
    features_json TEXT NOT NULL,
    y_pred DOUBLE PRECISION NOT NULL,
    y_low DOUBLE PRECISION NOT NULL,
    y_high DOUBLE PRECISION NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    actual_y DOUBLE PRECISION
)
"""

PREDICTION_LOGS_PG_DDL = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    id SERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    client_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    is_shadow INTEGER NOT NULL DEFAULT 0,
    features_json TEXT NOT NULL,
    y_pred DOUBLE PRECISION NOT NULL,
    y_low DOUBLE PRECISION NOT NULL,
    y_high DOUBLE PRECISION NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    actual_y DOUBLE PRECISION
)
"""


class PredictionLogStore:
    """Stores every production & shadow inference event for drift monitoring and A/B analytics."""

    def __init__(self, db_url: str | None = None) -> None:
        self.db_url = resolve_database_url(db_url)
        self._engine = create_engine(self.db_url)
        ddl = PREDICTION_LOGS_PG_DDL if "postgres" in self.db_url else PREDICTION_LOGS_DDL
        try:
            with self._engine.begin() as conn:
                conn.execute(text(ddl))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Prediction log database unavailable: {}", type(exc).__name__)

    def log_prediction(
        self,
        request_id: str,
        client_id: str,
        model_version: str,
        model_alias: str,
        features: dict[str, Any],
        y_pred: float,
        y_low: float,
        y_high: float,
        latency_ms: float,
        is_shadow: bool = False,
        actual_y: float | None = None,
    ) -> None:
        """Persist a single inference event."""
        sql = text(
            """
            INSERT INTO prediction_logs (
                request_id, created_at, client_id, model_version, model_alias,
                is_shadow, features_json, y_pred, y_low, y_high, latency_ms, actual_y
            ) VALUES (
                :request_id, :created_at, :client_id, :model_version, :model_alias,
                :is_shadow, :features_json, :y_pred, :y_low, :y_high, :latency_ms, :actual_y
            )
            """
        )
        with self._engine.begin() as conn:
            conn.execute(
                sql,
                {
                    "request_id": request_id,
                    "created_at": datetime.now(UTC).isoformat(),
                    "client_id": client_id,
                    "model_version": model_version,
                    "model_alias": model_alias,
                    "is_shadow": 1 if is_shadow else 0,
                    "features_json": json.dumps(features),
                    "y_pred": float(y_pred),
                    "y_low": float(y_low),
                    "y_high": float(y_high),
                    "latency_ms": float(latency_ms),
                    "actual_y": float(actual_y) if actual_y is not None else None,
                },
            )

    def fetch_recent(self, limit: int = 5000) -> list[dict[str, Any]]:
        """Retrieve recent logged inference records."""
        sql = text(
            """
            SELECT request_id, created_at, client_id, model_version, model_alias,
                   is_shadow, features_json, y_pred, y_low, y_high, latency_ms, actual_y
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT :lim
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(sql, {"lim": limit}).mappings().all()
        return [dict(r) for r in rows]

    def close(self) -> None:
        """Dispose SQLAlchemy connection pool."""
        self._engine.dispose()
