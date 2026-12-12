"""Shadow and Canary Traffic Router with deterministic SHA-256 sticky hashing (v0.6)."""

from __future__ import annotations

import hashlib
from typing import Literal

from loguru import logger

from cloudpulse.serving.feature_store import OnlineFeatureStoreClient
from cloudpulse.serving.predictor import ONNXETAPredictor
from cloudpulse.serving.schemas import PredictRequest

RoutingMode = Literal["single", "shadow", "canary"]


def sticky_bucket(client_id: str) -> float:
    """Map client_id deterministically to [0.0, 1.0) via SHA-256 for consistent Canary assignment."""
    digest = hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) / float(0xFFFFFFFF)


class TrafficRouter:
    """Routes live inference traffic between @champion and @challenger safely."""

    def __init__(
        self,
        champion: ONNXETAPredictor,
        challenger: ONNXETAPredictor | None = None,
        mode: RoutingMode = "shadow",
        canary_ratio: float = 0.20,
    ) -> None:
        self.champion = champion
        self.challenger = challenger
        self.mode: RoutingMode = mode if challenger is not None else "single"
        self.canary_ratio = min(max(canary_ratio, 0.0), 1.0)

    def select_primary(self, client_id: str) -> ONNXETAPredictor:
        """Select primary model serving the user response."""
        if (
            self.mode == "canary"
            and self.challenger is not None
            and sticky_bucket(client_id) < self.canary_ratio
        ):
            return self.challenger
        return self.champion

    def run_shadow_safe(
        self,
        req: PredictRequest,
        feature_store: OnlineFeatureStoreClient,
    ) -> tuple[float, float, float, float, float, dict[str, object]] | None:
        """Execute @challenger in Shadow mode with full exception isolation (never impacts user)."""
        if self.mode != "shadow" or self.challenger is None:
            return None
        try:
            return self.challenger.predict_one(req, feature_store)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Isolated shadow @challenger error (user unaffected): {}", exc)
            return None
