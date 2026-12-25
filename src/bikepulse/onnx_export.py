"""Модель LightGBM у форматі ONNX і доказ, що прогнози не змінилися (лекція 5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxmltools.convert import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType


def open_session(path: Path, threads: int = 1) -> ort.InferenceSession:
    """Один потік на запит: паралельність дає сервер, а не модель."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return session.run(None, {"x": x.astype(np.float32, copy=False)})[0].ravel()


def max_difference(model: Any, session: ort.InferenceSession, x: np.ndarray) -> float:
    """Найбільша розбіжність двох рушіїв на тих самих рядках, у хвилинах."""
    return float(np.max(np.abs(model.predict(x) - predict(session, x))))


def export(model: Any, x_check: np.ndarray, path: Path, meta: dict, tolerance: float = 1e-3) -> float:
    """Зберігає граф лише тоді, коли він рахує так само, як оригінал."""
    onx = convert_lightgbm(model, initial_types=[("x", FloatTensorType([None, x_check.shape[1]]))], target_opset=15)
    tmp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(onx.SerializeToString())
    diff = max_difference(model, open_session(tmp), x_check)
    if diff >= tolerance:
        tmp.unlink()
        raise ValueError(f"Прогнози розійшлися на {diff:.4f} хв, дозволено {tolerance}")
    tmp.replace(path)
    info = {**meta, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "max_diff": diff}
    path.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return diff
