"""Місто після випуску моделі: звичайний квітень і шість способів його зіпсувати."""
from __future__ import annotations

import numpy as np
import pandas as pd

PER_DAY = 480  # поїздка кожні три хвилини, як у березні


def city(start: str, days: int, seed: int = 1, heat: float = 0, tourists: float = 1, bridge: float = 0,
         clock: int = 0, fahrenheit: bool = False, slower: float = 0, per_day: int = PER_DAY) -> pd.DataFrame:
    """Ті самі закони, що й у bikepulse.data. `temp_seen` надіслав датчик, `temp_c` була насправді."""
    n, rng = days * per_day, np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq=f"{1440 // per_day}min")
    hour = ts.hour.to_numpy()
    weekend = (ts.dayofweek.to_numpy() >= 5).astype(float)
    station = rng.integers(1, 41, n)
    hub = (station <= 4).astype(float)
    km = np.clip(rng.lognormal(1.0, 0.55, n) * tourists, 0.3, 18.0)
    noise = rng.normal(0, 2.0, n)
    temp = 12 + heat + 7 * np.sin(2 * np.pi * hour / 24) + noise
    rush = ((hour >= 8) & (hour <= 10)) | ((hour >= 17) & (hour <= 19))
    real = 3.2 + 3.6 * km + 2.8 * rush + 3.5 * hub + 1.4 * weekend - 0.08 * temp + 2.2 + slower + rng.normal(0, 1.8, n)
    real += np.where((station >= 11) & (station <= 20), bridge, 0)  # міст закрили: ці десять станцій їдуть в об'їзд
    seen = 12 + heat + 7 * np.sin(2 * np.pi * (hour - clock) / 24) + noise  # clock: датчик живе в іншому поясі
    if fahrenheit:
        seen = seen * 9 / 5 + 32
    return pd.DataFrame({"pickup_ts": ts, "station_id": station, "is_hub": hub, "distance_km": km.round(3), "hour": hour,
                         "is_weekend": weekend, "temp_c": seen.round(2), "duration_min": np.clip(real, 1.5, 85).round(3)})


WORLDS: dict[str, dict] = {
    "звичайний тиждень": {},
    "спека, +8 градусів": {"heat": 8},
    "туристи їздять далі": {"tourists": 1.35},
    "закрили міст": {"bridge": 7},
    "місто стало повільнішим": {"slower": 2.2},
    "годинник датчика збився": {"clock": 8},
    "датчик у Фаренгейтах": {"fahrenheit": True},
}
