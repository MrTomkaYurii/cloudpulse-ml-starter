"""Online Feature Store client (<5ms lookup with in-memory TTL cache + Neon PG / SQLite)."""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import create_engine, text

from cloudpulse.pipelines.ct_pipeline import resolve_database_url


@dataclass(frozen=True)
class ZoneOnlineFeatures:
    """Real-time zone rolling aggregates fetched from Online Feature Store."""

    pu_zone_trips_1h: float
    pu_zone_mean_eta_1h: float
    pu_zone_trips_24h: float
    pu_zone_mean_eta_24h: float
    route_past_count: float
    route_bayesian_eta: float
    cache_hit: bool


DEFAULT_FALLBACK = ZoneOnlineFeatures(
    pu_zone_trips_1h=15.0,
    pu_zone_mean_eta_1h=12.5,
    pu_zone_trips_24h=320.0,
    pu_zone_mean_eta_24h=12.5,
    route_past_count=20.0,
    route_bayesian_eta=12.5,
    cache_hit=False,
)


class OnlineFeatureStoreClient:
    """Low-latency Online Feature Store reader with TTL cache and graceful fallback."""

    def __init__(self, db_url: str | None = None, ttl_seconds: float = 300.0) -> None:
        self.db_url = resolve_database_url(db_url)
        self.ttl_seconds = ttl_seconds
        self._engine = create_engine(self.db_url)
        self._cache: dict[int, tuple[float, ZoneOnlineFeatures]] = {}

    def get_zone_features(self, pickup_zone: int) -> ZoneOnlineFeatures:
        """Fetch online features for pickup_zone in <5ms (TTL cache -> DB -> fallback)."""
        now = time.monotonic()
        cached = self._cache.get(pickup_zone)
        if cached is not None and (now - cached[0]) < self.ttl_seconds:
            f = cached[1]
            return ZoneOnlineFeatures(
                pu_zone_trips_1h=f.pu_zone_trips_1h,
                pu_zone_mean_eta_1h=f.pu_zone_mean_eta_1h,
                pu_zone_trips_24h=f.pu_zone_trips_24h,
                pu_zone_mean_eta_24h=f.pu_zone_mean_eta_24h,
                route_past_count=f.route_past_count,
                route_bayesian_eta=f.route_bayesian_eta,
                cache_hit=True,
            )

        try:
            sql = text(
                """
                SELECT pu_zone_trips_1h, pu_zone_mean_eta_1h,
                       pu_zone_trips_24h, pu_zone_mean_eta_24h
                FROM zone_online_features
                WHERE pu_location_id = :zone_id
                """
            )
            with self._engine.connect() as conn:
                row = conn.execute(sql, {"zone_id": pickup_zone}).fetchone()
            if row is not None:
                feats = ZoneOnlineFeatures(
                    pu_zone_trips_1h=float(row[0]),
                    pu_zone_mean_eta_1h=float(row[1]),
                    pu_zone_trips_24h=float(row[2]),
                    pu_zone_mean_eta_24h=float(row[3]),
                    route_past_count=20.0,
                    route_bayesian_eta=float(row[3]),
                    cache_hit=False,
                )
                self._cache[pickup_zone] = (now, feats)
                return feats
        except Exception:  # noqa: BLE001
            pass

        self._cache[pickup_zone] = (now, DEFAULT_FALLBACK)
        return DEFAULT_FALLBACK

    def close(self) -> None:
        """Dispose SQLAlchemy connection pool."""
        self._engine.dispose()
