"""Database URL resolution without heavy imports: the API must not load LightGBM and MLflow."""

from __future__ import annotations

import os


def resolve_database_url(explicit_url: str | None = None) -> str:
    """Resolve Online Feature Store DB URL: Neon PostgreSQL (env) or local SQLite fallback."""
    if explicit_url:
        return explicit_url
    env_url = os.getenv("NEON_DATABASE_URL") or os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    return "sqlite:///cloudpulse_online.db"
