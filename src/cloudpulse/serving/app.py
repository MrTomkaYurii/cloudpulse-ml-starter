"""Production FastAPI ML microservice with Online Feature Lookup & async prediction logging."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException

from cloudpulse import __version__
from cloudpulse.serving.db import PredictionLogStore
from cloudpulse.serving.feature_store import OnlineFeatureStoreClient
from cloudpulse.serving.predictor import ONNXETAPredictor
from cloudpulse.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)


def create_app(
    champion_onnx: Path | None = None,
    conformal_json: Path | None = None,
    db_url: str | None = None,
) -> FastAPI:
    """Application factory supporting clean dependency injection for tests and cloud deployment."""
    onnx_path = champion_onnx or Path(os.getenv("CLOUDPULSE_ONNX_PATH", "artifacts/champion.onnx"))
    conf_path = conformal_json or Path(
        os.getenv("CLOUDPULSE_CONFORMAL_PATH", "artifacts/conformal_champion.json")
    )

    state: dict[str, Any] = {
        "ready": False,
        "predictor": None,
        "feature_store": None,
        "log_store": None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state["feature_store"] = OnlineFeatureStoreClient(db_url=db_url)
        state["log_store"] = PredictionLogStore(db_url=db_url)
        if onnx_path.exists():
            state["predictor"] = ONNXETAPredictor.from_artifacts(
                onnx_path=onnx_path,
                conformal_json=conf_path,
                model_version=f"cloudpulse-v{__version__}",
                model_alias="champion",
            )
            state["ready"] = True
        try:
            yield
        finally:
            if state["feature_store"] is not None:
                state["feature_store"].close()
            if state["log_store"] is not None:
                state["log_store"].close()

    app = FastAPI(
        title="CloudPulse ETA Prediction API",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.cloudpulse = state

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        if not state["ready"] or state["predictor"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return {"ready": True, "model_version": state["predictor"].model_version}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        if state["predictor"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        pred: ONNXETAPredictor = state["predictor"]
        return {
            "model_version": pred.model_version,
            "model_alias": pred.model_alias,
            "n_features": pred.n_features,
            "conformal_quantile_90": pred.conformal_quantile,
            "onnx_path": str(pred.onnx_path),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, background_tasks: BackgroundTasks) -> PredictResponse:
        if state["predictor"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        pred: ONNXETAPredictor = state["predictor"]
        fs: OnlineFeatureStoreClient = state["feature_store"]
        log_store: PredictionLogStore = state["log_store"]

        req_id = uuid.uuid4().hex[:16]
        y_hat, low, high, inf_ms, fs_ms, feat_dict = pred.predict_one(req, fs)
        total_ms = round(inf_ms + fs_ms, 3)

        background_tasks.add_task(
            log_store.log_prediction,
            request_id=req_id,
            client_id=req.client_id,
            model_version=pred.model_version,
            model_alias=pred.model_alias,
            features=feat_dict,
            y_pred=y_hat,
            y_low=low,
            y_high=high,
            latency_ms=total_ms,
            is_shadow=False,
        )

        return PredictResponse(
            request_id=req_id,
            eta_minutes=y_hat,
            interval_low=low,
            interval_high=high,
            confidence_level=0.90,
            model_version=pred.model_version,
            model_alias=pred.model_alias,
            latency_ms=total_ms,
            feature_lookup_ms=fs_ms,
        )

    @app.post("/predict_batch", response_model=BatchPredictResponse)
    def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
        if state["predictor"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        pred: ONNXETAPredictor = state["predictor"]
        fs: OnlineFeatureStoreClient = state["feature_store"]

        results, elapsed_ms = pred.predict_batch(req.trips, fs)
        per_item_ms = round(elapsed_ms / max(len(results), 1), 3)
        preds = [
            PredictResponse(
                request_id=uuid.uuid4().hex[:16],
                eta_minutes=y_hat,
                interval_low=low,
                interval_high=high,
                confidence_level=0.90,
                model_version=pred.model_version,
                model_alias=pred.model_alias,
                latency_ms=per_item_ms,
                feature_lookup_ms=0.0,
            )
            for y_hat, low, high, _ in results
        ]
        return BatchPredictResponse(
            count=len(preds),
            total_latency_ms=elapsed_ms,
            predictions=preds,
        )

    return app


app = create_app()
