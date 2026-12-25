"""Безпечне збереження моделі та аліаси в реєстрі MLflow (лекція 3)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import skops.io as sio

# Типи, які ми прочитали й свідомо дозволили. Усе інше зупиняє завантаження.
TRUSTED = ["collections.OrderedDict", "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMRegressor"]


class UnsafeModelError(RuntimeError):
    """У файлі моделі знайдено тип, якого немає в білому списку."""


def unknown_types(path: Path) -> list[str]:
    """Читає опис файлу й нічого не виконує."""
    return [t for t in sio.get_untrusted_types(file=path) if t not in TRUSTED]


def save_model(model: Any, path: Path) -> str:
    """Зберігає модель у skops і повертає SHA-256 файлу."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path: Path) -> Any:
    """Завантажує модель лише тоді, коли всі типи відомі."""
    if bad := unknown_types(path):
        raise UnsafeModelError(f"Невідомі типи: {bad}")
    return sio.load(path, trusted=TRUSTED)
