"""ONNX Runtime predictor with Online Feature Assembly and Split Conformal intervals (v0.5)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from loguru import logger

from cloudpulse.serving.feature_store import OnlineFeatureStoreClient, ZoneOnlineFeatures
from cloudpulse.serving.schemas import PredictRequest


class ONNXETAPredictor:
    """Thread-safe ONNX Runtime inference engine with conformal uncertainty bounds."""

    def __init__(
        self,
        onnx_path: Path,
        conformal_quantile: float = 6.5,
        model_version: str = "v0.5-onnx",
        model_alias: str = "champion",
    ) -> None:
        self.onnx_path = onnx_path
        self.conformal_quantile = conformal_quantile
        self.model_version = model_version
        self.model_alias = model_alias

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self.n_features = int(self._session.get_inputs()[0].shape[1])

        # Warm-up inference to avoid first-request latency spike
        dummy = np.zeros((1, self.n_features), dtype=np.float32)
        _ = self._session.run(None, {self._input_name: dummy})
        logger.info(
            "Loaded ONNX model '{}' ({} features, q90=±{:.2f}m, alias=@{})",
            onnx_path.name,
            self.n_features,
            self.conformal_quantile,
            self.model_alias,
        )

    @classmethod
    def from_artifacts(
        cls,
        onnx_path: Path,
        conformal_json: Path | None = None,
        model_version: str = "v0.5-onnx",
        model_alias: str = "champion",
    ) -> ONNXETAPredictor:
        """Instantiate predictor and load calibrated Conformal quantile from JSON if present."""
        q90 = 6.5
        if conformal_json is not None and conformal_json.exists():
            data = json.loads(conformal_json.read_text(encoding="utf-8"))
            q90 = float(data.get("quantile_q", q90))
        return cls(
            onnx_path=onnx_path,
            conformal_quantile=q90,
            model_version=model_version,
            model_alias=model_alias,
        )

    def assemble_feature_vector(
        self,
        req: PredictRequest,
        online: ZoneOnlineFeatures,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Assemble strictly ordered 15-feature float32 vector matching PIT_FEATURE_COLUMNS."""
        hour = req.pickup_datetime.hour
        dow = req.pickup_datetime.isoweekday()
        is_weekend = 1.0 if dow >= 6 else 0.0
        angle = 2.0 * math.pi * hour / 24.0
        h_sin = math.sin(angle)
        h_cos = math.cos(angle)

        feat_dict: dict[str, Any] = {
            "trip_distance": float(req.trip_distance),
            "PULocationID": float(req.pickup_zone),
            "DOLocationID": float(req.dropoff_zone),
            "passenger_count": float(req.passenger_count),
            "pickup_hour": float(hour),
            "pickup_dayofweek": float(dow),
            "is_weekend": is_weekend,
            "hour_sin": h_sin,
            "hour_cos": h_cos,
            "pu_zone_trips_1h": online.pu_zone_trips_1h,
            "pu_zone_mean_eta_1h": online.pu_zone_mean_eta_1h,
            "pu_zone_trips_24h": online.pu_zone_trips_24h,
            "pu_zone_mean_eta_24h": online.pu_zone_mean_eta_24h,
            "route_past_count": online.route_past_count,
            "route_bayesian_eta": online.route_bayesian_eta,
        }
        vec = np.array([list(feat_dict.values())[: self.n_features]], dtype=np.float32)
        return vec, feat_dict

    def predict_one(
        self,
        req: PredictRequest,
        feature_store: OnlineFeatureStoreClient,
    ) -> tuple[float, float, float, float, float, dict[str, Any]]:
        """Execute Online Feature Lookup + ONNX inference + Conformal bounds."""
        t_fs0 = time.perf_counter()
        online = feature_store.get_zone_features(req.pickup_zone)
        fs_ms = (time.perf_counter() - t_fs0) * 1000.0

        t_inf0 = time.perf_counter()
        vec, feat_dict = self.assemble_feature_vector(req, online)
        y_hat = float(np.asarray(self._session.run(None, {self._input_name: vec})[0]).ravel()[0])
        y_hat = max(y_hat, 0.5)
        low = max(y_hat - self.conformal_quantile, 0.5)
        high = y_hat + self.conformal_quantile
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        return round(y_hat, 3), round(low, 3), round(high, 3), round(inf_ms, 3), round(fs_ms, 3), feat_dict

    def predict_batch(
        self,
        requests: list[PredictRequest],
        feature_store: OnlineFeatureStoreClient,
    ) -> tuple[list[tuple[float, float, float, dict[str, Any]]], float]:
        """Vectorized ONNX batch inference."""
        t0 = time.perf_counter()
        rows: list[np.ndarray] = []
        dicts: list[dict[str, Any]] = []
        for req in requests:
            online = feature_store.get_zone_features(req.pickup_zone)
            vec, f_dict = self.assemble_feature_vector(req, online)
            rows.append(vec[0])
            dicts.append(f_dict)
        mat = np.asarray(rows, dtype=np.float32)
        preds = np.asarray(self._session.run(None, {self._input_name: mat})[0]).ravel()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out: list[tuple[float, float, float, dict[str, Any]]] = []
        for y_val, f_dict in zip(preds, dicts, strict=True):
            y_hat = max(float(y_val), 0.5)
            out.append(
                (
                    round(y_hat, 3),
                    round(max(y_hat - self.conformal_quantile, 0.5), 3),
                    round(y_hat + self.conformal_quantile, 3),
                    f_dict,
                )
            )
        return out, round(elapsed_ms, 3)

    def predict_raw_array(self, x: np.ndarray) -> np.ndarray:
        """Run raw float32 batch matrix through ONNX Runtime session."""
        mat = np.asarray(x, dtype=np.float32)
        return np.asarray(self._session.run(None, {self._input_name: mat})[0]).ravel()
