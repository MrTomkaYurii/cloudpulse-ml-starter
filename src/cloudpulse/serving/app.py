"""Production FastAPI service with Shadow/Canary TrafficRouter, /ab-report, and Web UI (v0.6)."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response

from cloudpulse import __version__
from cloudpulse.serving.ab_analytics import build_ab_report
from cloudpulse.serving.db import PredictionLogStore
from cloudpulse.serving.feature_store import OnlineFeatureStoreClient
from cloudpulse.serving.metrics import observe_prediction, render_prometheus_metrics
from cloudpulse.serving.predictor import ONNXETAPredictor
from cloudpulse.serving.router import RoutingMode, TrafficRouter
from cloudpulse.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)

UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>CloudPulse ML Platform</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; }
    .card { border: 1px solid #cbd5e1; border-radius: 10px; padding: 1.2rem; background: #f8fafc; }
    label { display: block; margin-top: 0.6rem; font-weight: 600; font-size: 0.9rem; }
    input { width: 100%; padding: 0.45rem; margin-top: 0.2rem; border: 1px solid #94a3b8; }
    button { margin-top: 1rem; padding: 0.6rem 1.2rem; background: #2563eb; color: #fff; border: 0; }
    pre { background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>CloudPulse ML Platform</h1>
  <p>ONNX Runtime + Online Feature Store + Split Conformal + Shadow/Canary Router</p>
  <div class="card">
    <label>Pickup Zone (1-265) <input id="pu" type="number" value="132" /></label>
    <label>Dropoff Zone (1-265) <input id="do" type="number" value="161" /></label>
    <label>Trip Distance (miles) <input id="dist" type="number" step="0.1" value="14.5" /></label>
    <label>Pickup Datetime (ISO) <input id="dt" type="text" value="2024-03-15T18:15:00" /></label>
    <label>Client ID <input id="cid" type="text" value="student_demo_1" /></label>
    <button onclick="runPredict()">Predict ETA + 90% Interval</button>
    <button onclick="loadAB()" style="background:#0d9488;margin-left:0.5rem;">/ab-report</button>
  </div>
  <pre id="out">Click Predict...</pre>
  <script>
    async function runPredict() {
      const payload = {
        pickup_zone: Number(document.getElementById('pu').value),
        dropoff_zone: Number(document.getElementById('do').value),
        trip_distance: Number(document.getElementById('dist').value),
        pickup_datetime: document.getElementById('dt').value,
        passenger_count: 1.0,
        client_id: document.getElementById('cid').value
      };
      const opts = {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      };
      const res = await fetch('/predict', opts);
      document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
    }
    async function loadAB() {
      const res = await fetch('/ab-report');
      document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>"""


def create_app(
    champion_onnx: Path | None = None,
    challenger_onnx: Path | None = None,
    conformal_json: Path | None = None,
    db_url: str | None = None,
    routing_mode: RoutingMode | None = None,
    canary_ratio: float | None = None,
) -> FastAPI:
    """Application factory supporting Shadow/Canary routing, Online Feature Lookup & Web UI."""
    onnx_champ = champion_onnx or Path(os.getenv("CLOUDPULSE_ONNX_PATH", "artifacts/champion.onnx"))
    onnx_chall = challenger_onnx or Path(
        os.getenv("CLOUDPULSE_CHALLENGER_ONNX_PATH", "artifacts/challenger.onnx")
    )
    conf_path = conformal_json or Path(
        os.getenv("CLOUDPULSE_CONFORMAL_PATH", "artifacts/conformal_champion.json")
    )
    mode = routing_mode or cast(RoutingMode, os.getenv("ROUTING_MODE", "shadow"))
    ratio = canary_ratio if canary_ratio is not None else float(os.getenv("CANARY_RATIO", "0.20"))

    state: dict[str, Any] = {
        "ready": False,
        "router": None,
        "feature_store": None,
        "log_store": None,
        "canary_ratio": ratio,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state["feature_store"] = OnlineFeatureStoreClient(db_url=db_url)
        state["log_store"] = PredictionLogStore(db_url=db_url)
        if onnx_champ.exists():
            champ = ONNXETAPredictor.from_artifacts(
                onnx_path=onnx_champ,
                conformal_json=conf_path,
                model_version=f"cloudpulse-v{__version__}-champ",
                model_alias="champion",
            )
            chall = (
                ONNXETAPredictor.from_artifacts(
                    onnx_path=onnx_chall,
                    conformal_json=conf_path,
                    model_version=f"cloudpulse-v{__version__}-chall",
                    model_alias="challenger",
                )
                if onnx_chall.exists()
                else None
            )
            state["router"] = TrafficRouter(champion=champ, challenger=chall, mode=mode, canary_ratio=ratio)
            state["ready"] = True
        try:
            yield
        finally:
            if state["feature_store"] is not None:
                state["feature_store"].close()
            if state["log_store"] is not None:
                state["log_store"].close()

    app = FastAPI(title="CloudPulse ETA Prediction API", version=__version__, lifespan=lifespan)
    app.state.cloudpulse = state

    @app.get("/", response_class=HTMLResponse)
    def index_ui() -> HTMLResponse:
        return HTMLResponse(content=UI_HTML)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        if not state["ready"] or state["router"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        router: TrafficRouter = state["router"]
        return {
            "ready": True,
            "routing_mode": router.mode,
            "canary_ratio": router.canary_ratio,
            "champion_version": router.champion.model_version,
            "challenger_loaded": router.challenger is not None,
        }

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        if state["router"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        router: TrafficRouter = state["router"]
        pred = router.champion
        return {
            "model_version": pred.model_version,
            "model_alias": pred.model_alias,
            "n_features": pred.n_features,
            "conformal_quantile_90": pred.conformal_quantile,
            "routing_mode": router.mode,
            "canary_ratio": router.canary_ratio,
        }

    @app.get("/ab-report")
    def ab_report() -> dict[str, Any]:
        log_store: PredictionLogStore = state["log_store"]
        return build_ab_report(log_store, expected_canary_ratio=state["canary_ratio"])

    @app.get("/metrics")
    def metrics() -> Response:
        payload, content_type = render_prometheus_metrics()
        return Response(content=payload, media_type=content_type)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, background_tasks: BackgroundTasks) -> PredictResponse:
        if state["router"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        router: TrafficRouter = state["router"]
        fs: OnlineFeatureStoreClient = state["feature_store"]
        log_store: PredictionLogStore = state["log_store"]

        req_id = uuid.uuid4().hex[:16]
        primary = router.select_primary(req.client_id)
        y_hat, low, high, inf_ms, fs_ms, feat_dict = primary.predict_one(req, fs)
        total_ms = round(inf_ms + fs_ms, 3)
        observe_prediction(
            endpoint="/predict",
            model_alias=primary.model_alias,
            latency_ms=total_ms,
            eta_minutes=y_hat,
            interval_width=round(high - low, 3),
        )

        background_tasks.add_task(
            log_store.log_prediction,
            request_id=req_id,
            client_id=req.client_id,
            model_version=primary.model_version,
            model_alias=primary.model_alias,
            features=feat_dict,
            y_pred=y_hat,
            y_low=low,
            y_high=high,
            latency_ms=total_ms,
            is_shadow=False,
        )

        # Isolated background Shadow execution (zero latency impact on primary response)
        if router.mode == "shadow" and router.challenger is not None:

            def _shadow_task() -> None:
                res = router.run_shadow_safe(req, fs)
                if res is not None and router.challenger is not None:
                    sy, sl, sh, s_inf, s_fs, s_feat = res
                    log_store.log_prediction(
                        request_id=req_id,
                        client_id=req.client_id,
                        model_version=router.challenger.model_version,
                        model_alias="challenger",
                        features=s_feat,
                        y_pred=sy,
                        y_low=sl,
                        y_high=sh,
                        latency_ms=round(s_inf + s_fs, 3),
                        is_shadow=True,
                    )

            background_tasks.add_task(_shadow_task)

        return PredictResponse(
            request_id=req_id,
            eta_minutes=y_hat,
            interval_low=low,
            interval_high=high,
            confidence_level=0.90,
            model_version=primary.model_version,
            model_alias=primary.model_alias,
            latency_ms=total_ms,
            feature_lookup_ms=fs_ms,
        )

    @app.post("/predict_batch", response_model=BatchPredictResponse)
    def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
        if state["router"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        router: TrafficRouter = state["router"]
        pred = router.champion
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
        return BatchPredictResponse(count=len(preds), total_latency_ms=elapsed_ms, predictions=preds)

    @app.post("/explain")
    def explain(req: PredictRequest, top_k: int = 5) -> dict[str, Any]:
        """Real-time local feature attribution for a single prediction request (v0.9)."""
        if state["router"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        router: TrafficRouter = state["router"]
        pred = router.champion
        fs: OnlineFeatureStoreClient = state["feature_store"]
        y_hat, low, high, inf_ms, fs_ms, feat_dict = pred.predict_one(req, fs)

        # Compute fast vectorized marginal sensitivity against neutral baseline in ONNX
        import numpy as np

        names = list(feat_dict.keys())[: pred.n_features]
        base_vec = [float(feat_dict[k]) for k in names]
        neutral = [0.0] * len(names)

        # Stack [neutral, pert_0, pert_1, ..., pert_{d-1}] for a single vectorized ONNX call
        batch = np.tile(np.asarray(base_vec, dtype=np.float32), (len(names) + 1, 1))
        batch[0, :] = np.asarray(neutral, dtype=np.float32)
        for idx in range(len(names)):
            batch[idx + 1, idx] = 0.0

        preds_vec = pred.predict_raw_array(batch)
        base_pred = float(preds_vec[0])
        raw_contribs = [float(y_hat - float(preds_vec[idx + 1])) for idx in range(len(names))]

        # Normalize contributions so Local Accuracy (base + sum == y_hat) holds exactly
        total_delta = y_hat - base_pred
        raw_sum = sum(raw_contribs)
        if abs(raw_sum) > 1e-6:
            scale = total_delta / raw_sum
            scaled = [c * scale for c in raw_contribs]
        else:
            scaled = [total_delta / max(len(names), 1)] * len(names)
        ranked = sorted(range(len(names)), key=lambda i: abs(scaled[i]), reverse=True)[:top_k]
        top_factors = [
            {
                "feature": names[i],
                "value": round(base_vec[i], 4),
                "shap_minutes": round(scaled[i], 4),
            }
            for i in ranked
        ]
        acc_err = round(abs((base_pred + sum(scaled)) - y_hat), 7)
        return {
            "eta_minutes": y_hat,
            "interval_low": low,
            "interval_high": high,
            "base_value": round(base_pred, 4),
            "local_accuracy_error": acc_err,
            "latency_ms": round(inf_ms + fs_ms, 3),
            "top_factors": top_factors,
        }

    return app


app = create_app()
