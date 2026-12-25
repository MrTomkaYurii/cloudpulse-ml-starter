"""Полегшена версія випуску: дві формули замість моделей, без HTTP і бази (лекція 5, підрозділ 5.12)."""

from __future__ import annotations

import hashlib
import logging
import random
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Literal

import numpy as np
from scipy.stats import chi2

logger = logging.getLogger("bikepulse.router")

RoutingMode = Literal["shadow", "canary"]
ModelFn = Callable[[dict[str, Any]], float]


def sticky_bucket(client_id: str, salt: str = "bikepulse_v06") -> float:
    """Детерміноване відображення (salt, client_id) -> [0.0, 1.0) через SHA-256.

    Використовує старші 64 біти (16 hex-символів) дайджесту SHA-256.
    Забезпечує рівномірний розподіл, кросплатформну відтворюваність і
    статистичну ортогональність експериментів при зміні параметра salt.
    """
    payload = f"{salt}:{client_id}".encode()
    digest_hex = hashlib.sha256(payload).hexdigest()
    return int(digest_hex[:16], 16) / float(16**16)


@dataclass(frozen=True)
class RouteEvent:
    """Незмінний запис телеметрії одного обробленого запиту POST /predict."""

    client_id: str
    bucket: float
    mode: RoutingMode
    served_by: Literal["champion", "challenger"]
    prediction: float
    champion_latency_ms: float | None = None
    challenger_latency_ms: float | None = None
    shadow_prediction: float | None = None
    challenger_error: str | None = None


@dataclass
class TrafficRouter:
    """Маршрутизатор прогресивної доставки з гарантією Shadow Fault Isolation."""

    champion_fn: ModelFn
    challenger_fn: ModelFn
    mode: RoutingMode = "shadow"
    canary_ratio: float = 0.20
    salt: str = "bikepulse_v06"
    events: list[RouteEvent] = field(default_factory=list)

    def _safe_invoke(self, model_fn: ModelFn, features: dict[str, Any]) -> tuple[float | None, float, str | None]:
        """Виконує інференс із вимірюванням латентності та перехопленням винятків."""
        t0 = time.perf_counter()
        try:
            pred = float(model_fn(features))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return pred, latency_ms, None
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Isolated challenger failure: %s", exc)
            return None, latency_ms, f"{type(exc).__name__}: {exc}"

    def route(self, client_id: str, features: dict[str, Any]) -> dict[str, Any]:
        """Маршрутизує запит клієнта згідно з активною стратегією (shadow або canary)."""
        bucket = sticky_bucket(client_id=client_id, salt=self.salt)

        if self.mode == "shadow":
            # 1. Клієнт ЗАВЖДИ отримує відповідь від перевіреної моделі @champion
            t0 = time.perf_counter()
            champ_pred = float(self.champion_fn(features))
            champ_ms = (time.perf_counter() - t0) * 1000.0

            # 2. Тіньовий виклик @challenger в ізольованому try/except-контурі
            # У FastAPI продакшн-ендпойнті цей виклик виноситься у BackgroundTasks
            chall_pred, chall_ms, chall_err = self._safe_invoke(self.challenger_fn, features)

            event = RouteEvent(
                client_id=client_id,
                bucket=bucket,
                mode="shadow",
                served_by="champion",
                prediction=champ_pred,
                champion_latency_ms=champ_ms,
                challenger_latency_ms=chall_ms if chall_err is None else None,
                shadow_prediction=chall_pred,
                challenger_error=chall_err,
            )
            self.events.append(event)
            return {
                "status_code": 200,
                "served_by": "champion",
                "predicted_duration_min": round(champ_pred, 3),
                "shadow_isolated_error": chall_err is not None,
            }

        # Режим Canary Release: детермінований спліт за порогом canary_ratio
        if bucket < self.canary_ratio:
            chall_pred, chall_ms, chall_err = self._safe_invoke(self.challenger_fn, features)
            if chall_err is None and chall_pred is not None:
                self.events.append(
                    RouteEvent(
                        client_id=client_id,
                        bucket=bucket,
                        mode="canary",
                        served_by="challenger",
                        prediction=chall_pred,
                        challenger_latency_ms=chall_ms,
                    )
                )
                return {
                    "status_code": 200,
                    "served_by": "challenger",
                    "predicted_duration_min": round(chall_pred, 3),
                }
            # Fallback на @champion або логування збою без замовчування інциденту
            logger.error("Canary challenger error for %s: %s", client_id, chall_err)
            return {"status_code": 504, "served_by": "challenger", "error": chall_err}

        t0 = time.perf_counter()
        champ_pred = float(self.champion_fn(features))
        champ_ms = (time.perf_counter() - t0) * 1000.0
        self.events.append(
            RouteEvent(
                client_id=client_id,
                bucket=bucket,
                mode="canary",
                served_by="champion",
                prediction=champ_pred,
                champion_latency_ms=champ_ms,
            )
        )
        return {
            "status_code": 200,
            "served_by": "champion",
            "predicted_duration_min": round(champ_pred, 3),
        }


def check_srm(
    champion_live: int,
    challenger_live: int,
    challenger_shadow: int,
    expected_canary_ratio: float,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Перевіряє Sample Ratio Mismatch за критерієм Пірсона chi-square (df=1).

    Містить критичний продакшн-захист від хибнопозитивного SRM у чистому
    Shadow-режимі (коли challenger_live == 0, а challenger_shadow > 0).
    """
    # Захист від хибної тривоги в чистому Shadow-режимі!
    if challenger_live == 0 and challenger_shadow > 0:
        return {
            "srm_checked": False,
            "srm_detected": False,
            "reason": "shadow_mode_only",
            "chi2_stat": None,
            "p_value": None,
        }

    total_live = champion_live + challenger_live
    if total_live == 0 or not (0.0 < expected_canary_ratio < 1.0):
        return {
            "srm_checked": False,
            "srm_detected": False,
            "reason": "insufficient_or_degenerate_split",
            "chi2_stat": None,
            "p_value": None,
        }

    exp_champ = total_live * (1.0 - expected_canary_ratio)
    exp_chall = total_live * expected_canary_ratio
    chi2_stat = ((champion_live - exp_champ) ** 2) / exp_champ + ((challenger_live - exp_chall) ** 2) / exp_chall
    p_val = float(chi2.sf(chi2_stat, df=1))

    return {
        "srm_checked": True,
        "srm_detected": bool(p_val < alpha),
        "reason": "srm_alarm" if p_val < alpha else "ok",
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": p_val,
        "observed_canary_share": round(challenger_live / total_live, 6),
        "expected_canary_share": expected_canary_ratio,
    }


def build_ab_report(
    events: list[RouteEvent],
    expected_canary_ratio: float = 0.20,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Агрегує журнал RouteEvent у зведений діагностичний звіт /ab-report."""
    champ_live = sum(1 for e in events if e.served_by == "champion")
    chall_live = sum(1 for e in events if e.served_by == "challenger")
    chall_shadow = sum(1 for e in events if e.mode == "shadow" and (e.shadow_prediction is not None or e.challenger_error is not None))
    chall_errors = sum(1 for e in events if e.challenger_error is not None)

    shadow_diffs = [abs(e.shadow_prediction - e.prediction) for e in events if e.mode == "shadow" and e.shadow_prediction is not None]
    mad_shadow = float(np.mean(shadow_diffs)) if shadow_diffs else None

    champ_lat = [e.champion_latency_ms for e in events if e.champion_latency_ms is not None]
    chall_lat = [e.challenger_latency_ms for e in events if e.challenger_latency_ms is not None]
    p95_champ = float(np.percentile(champ_lat, 95)) if champ_lat else None
    p95_chall = float(np.percentile(chall_lat, 95)) if chall_lat else None
    p95_diff = round(p95_chall - p95_champ, 3) if (p95_champ is not None and p95_chall is not None) else None

    srm_report = check_srm(
        champion_live=champ_live,
        challenger_live=chall_live,
        challenger_shadow=chall_shadow,
        expected_canary_ratio=expected_canary_ratio,
        alpha=alpha,
    )

    return {
        "counts": {
            "total_events": len(events),
            "champion_live": champ_live,
            "challenger_live": chall_live,
            "challenger_shadow": chall_shadow,
            "challenger_errors": chall_errors,
        },
        "shadow_quality": {
            "mad_shadow_min": round(mad_shadow, 4) if mad_shadow is not None else None,
            "p95_champion_ms": round(p95_champ, 3) if p95_champ is not None else None,
            "p95_challenger_ms": round(p95_chall, 3) if p95_chall is not None else None,
            "p95_diff_ms": p95_diff,
        },
        "srm": srm_report,
    }


def wake_up_with_backoff(
    health_url: str,
    max_attempts: int = 6,
    base_delay_s: float = 2.0,
    max_delay_s: float = 30.0,
    timeout_s: float = 10.0,
) -> bool:
    """Пробуджує холодний контейнер HF Spaces за алгоритмом Full Jitter Backoff."""
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(health_url, timeout=timeout_s) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        cap = min(max_delay_s, base_delay_s * (2**attempt))
        sleep_s = random.uniform(0.0, cap)
        time.sleep(sleep_s)
    return False


def champion_model(features: dict[str, Any]) -> float:
    """Детермінована базова модель @champion (ETA у хвилинах)."""
    return 4.5 + 3.1 * float(features["distance_km"]) + 0.08 * float(features["hour"])


def challenger_model(features: dict[str, Any]) -> float:
    """Оновлена модель @challenger із уточненим коефіцієнтом навантаження."""
    return 4.3 + 3.05 * float(features["distance_km"]) + 0.11 * float(features["hour"])


def main(n_clients: int = 10_000) -> None:
    """Відтворює 3 еталонні експерименти BikePulse (гілка lec-06)."""
    sample_features = {"distance_km": 3.4, "hour": 18, "temp_c": 19.5}

    # Експеримент 1: Healthy Canary 20% (N = 10 000 клієнтів)
    healthy_router = TrafficRouter(
        champion_fn=champion_model,
        challenger_fn=challenger_model,
        mode="canary",
        canary_ratio=0.20,
        salt="bikepulse_v06",
    )
    for i in range(n_clients):
        healthy_router.route(f"rider_{i}", sample_features)
    rep_healthy = build_ab_report(healthy_router.events, expected_canary_ratio=0.20)
    print(
        f"Healthy Canary 20% (N={n_clients:,}): "
        f"chall={rep_healthy['counts']['challenger_live']} "
        f"({rep_healthy['srm']['observed_canary_share'] * 100:.2f}%) | "
        f"chi2={rep_healthy['srm']['chi2_stat']:.3f} | "
        f"p={rep_healthy['srm']['p_value']:.4f} | "
        f"SRM={rep_healthy['srm']['srm_detected']}"
    )

    # Експеримент 2: Broken Canary (15% тихий таймаут на @challenger)
    n_new = rep_healthy["counts"]["challenger_live"]
    lost = set(random.Random(42).sample(range(n_new), round(0.15 * n_new)))
    calls = count()

    def flaky_challenger(features: dict[str, Any]) -> float:
        if next(calls) in lost:
            raise TimeoutError("Silent upstream timeout on @challenger")
        return challenger_model(features)

    broken_router = TrafficRouter(
        champion_fn=champion_model,
        challenger_fn=flaky_challenger,
        mode="canary",
        canary_ratio=0.20,
        salt="bikepulse_v06",
    )
    for i in range(n_clients):
        broken_router.route(f"rider_{i}", sample_features)
    rep_broken = build_ab_report(broken_router.events, expected_canary_ratio=0.20)
    print(
        f"Broken Canary (15% timeout)  : "
        f"chall={rep_broken['counts']['challenger_live']} "
        f"({rep_broken['srm']['observed_canary_share'] * 100:.2f}%) | "
        f"chi2={rep_broken['srm']['chi2_stat']:.2f} | "
        f"p={rep_broken['srm']['p_value']:.2e} | "
        f"SRM={rep_broken['srm']['srm_detected']}"
    )

    # Експеримент 3: Shadow Fault Isolation (ін'єкція RuntimeError у @challenger)
    def crashing_challenger(features: dict[str, Any]) -> float:
        raise RuntimeError("Injected challenger failure")

    shadow_router = TrafficRouter(
        champion_fn=champion_model,
        challenger_fn=crashing_challenger,
        mode="shadow",
        canary_ratio=0.20,
        salt="bikepulse_v06",
    )
    statuses = [shadow_router.route(f"rider_{i}", sample_features)["status_code"] for i in range(100)]
    rep_shadow = build_ab_report(shadow_router.events, expected_canary_ratio=0.20)
    drops = sum(1 for s in statuses if s != 200)
    print(
        f"Shadow Fault Isolation: injected RuntimeError in @challenger -> "
        f"client HTTP 200 OK from @champion ({drops} drops), "
        f"SRM guard: checked={rep_shadow['srm']['srm_checked']} "
        f"({rep_shadow['srm']['reason']})"
    )


if __name__ == "__main__":
    main()
