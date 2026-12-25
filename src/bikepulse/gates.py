"""Чотири ворота для нової моделі (лекція 4)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GateConfig:
    min_gain: float = 0.05  # ворота 1: найменший корисний виграш, хв
    alpha: float = 0.05  # ворота 2: допустимий ризик прийняти випадковість за виграш
    n_boot: int = 2000
    max_slice_loss: float = 0.15  # ворота 3: наскільки може погіршитися важлива група, хв
    max_p95_ms: float = 5.0  # ворота 4: час одного запиту
    max_size_mb: float = 5.0


@dataclass(frozen=True)
class Decision:
    gain: float
    ci: tuple[float, float]
    p_value: float
    slice_loss: dict[str, float]
    p95_ms: float
    size_mb: float
    failed: tuple[str, ...] = field(default=())

    @property
    def approved(self) -> bool:
        return not self.failed


def paired_bootstrap(d: np.ndarray, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """Середні різниці у вибірках із поверненням."""
    rng = np.random.default_rng(seed)
    return np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])


def decide(
    e_champ: np.ndarray,
    e_new: np.ndarray,
    slices: dict[str, np.ndarray],
    p95_ms: float,
    size_mb: float,
    cfg: GateConfig = GateConfig(),
) -> Decision:
    """Порівнює абсолютні помилки двох моделей на ТИХ САМИХ поїздках."""
    if len(e_champ) != len(e_new):
        raise ValueError("Моделі треба порівнювати на однакових поїздках")
    d = e_champ - e_new  # плюс: нова модель краща на цій поїздці
    boot = paired_bootstrap(d, cfg.n_boot)
    p = float((1 + np.sum(boot <= 0)) / (cfg.n_boot + 1))
    loss = {name: float(-d[mask].mean()) for name, mask in slices.items()}
    failed = []
    if d.mean() < cfg.min_gain:
        failed.append("1 виграш")
    if p >= cfg.alpha:
        failed.append("2 випадковість")
    if any(v > cfg.max_slice_loss for v in loss.values()):
        failed.append("3 групи")
    if p95_ms > cfg.max_p95_ms or size_mb > cfg.max_size_mb:
        failed.append("4 швидкість і розмір")
    ci = tuple(float(q) for q in np.quantile(boot, [0.025, 0.975]))
    return Decision(float(d.mean()), ci, p, loss, p95_ms, size_mb, tuple(failed))
