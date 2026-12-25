"""Рівень 3. Чи поводиться модель розумно? Питаємо її так само, як питає користувач (лекція 6)."""
import numpy as np
import pytest

rng = np.random.default_rng(0)
# 500 випадкових ситуацій: станція, година, вихідний, температура
SITUATIONS = [(int(rng.integers(1, 41)), int(rng.integers(0, 24)), int(rng.integers(0, 2)), float(round(rng.uniform(0, 25), 1))) for _ in range(500)]


def rows(situation: tuple, km: np.ndarray) -> np.ndarray:
    station, hour, weekend, temp = situation
    out = np.tile(np.array([station, station <= 4, 0, hour, weekend, temp], dtype=np.float32), (len(km), 1))
    out[:, 2] = km
    return out


# ---------- MFT: прості поїздки, відповідь на які знає кожен велосипедист ----------
@pytest.mark.parametrize(("km", "low", "high"), [(0.5, 3, 9), (2, 7, 15), (5, 15, 28), (10, 30, 50)])
def test_mft_known_trips(ask, km, low, high):
    assert low <= ask(distance_km=km) <= high


def test_mft_speed_is_human(ask, limit_km):
    """На найдовшій дозволеній відстані середня швидкість має бути людською."""
    speed = limit_km / ask(distance_km=limit_km) * 60
    assert 6 <= speed <= 20, f"{limit_km} км зі швидкістю {speed:.0f} км/год"


# ---------- INV: це змінювати відповідь не повинно ----------
def test_inv_client_id(ask):
    assert len({ask(client_id=c) for c in ("u1", "u999", "rider_alpha", "corp_001")}) == 1


def test_inv_ordinary_stations_are_alike(model):
    km = np.array([2.0])
    y = [model(rows((s, 14, 0, 18.0), km))[0] for s in range(5, 41)]
    assert max(y) - min(y) < 0.5


# ---------- DIR: ми знаємо, в який бік має змінитися відповідь ----------
def test_dir_longer_is_never_faster(model, limit_km):
    km = np.arange(0.3, limit_km, 0.1, dtype=np.float32)
    drops = [float(np.max(np.maximum.accumulate(y) - y)) for y in (model(rows(s, km)) for s in SITUATIONS)]
    bad = sum(d > 1e-3 for d in drops)
    assert bad == 0, f"у {bad} ситуаціях із {len(drops)} довший шлях швидший, найгірше на {max(drops) * 60:.0f} с"


def test_dir_same_through_api(ask):
    """Те саме через HTTP: так ловимо переплутані колонки в самому сервісі."""
    y = [ask(distance_km=km) for km in (0.5, 1, 2, 3, 5, 8, 10)]
    assert y == sorted(y) and y[-1] - y[0] > 20


def test_dir_rush_hour_is_slower(ask):
    assert ask(start_at="2026-03-30T08:30:00+03:00") > ask(start_at="2026-03-30T13:30:00+03:00") + 1


# ---------- Зрізи та час ----------
def test_slices(exam, model):
    """Жодна помітна група поїздок не має бути забутою."""
    x, y, groups = exam
    err = np.abs(model(x) - y)
    ratio = {name: float(err[k].mean() / err.mean()) for name, k in groups.items() if k.sum() >= 30}
    assert len(ratio) >= 6
    assert max(ratio.values()) < 1.5, ratio


def test_latency_budget(model):
    import time

    x, ms = rows(SITUATIONS[0], np.array([2.0])), []
    for _ in range(500):
        t = time.perf_counter()
        model(x)
        ms.append((time.perf_counter() - t) * 1000)
    assert np.percentile(ms[100:], 95) < 5
