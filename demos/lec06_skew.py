"""Лекція 5, частина 2: модель та сама, а сервіс рахує годину інакше, ніж навчання."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from bikepulse.onnx_export import open_session, predict
from bikepulse.training import ALL
from lec06_release import riders_trips

df = riders_trips(3000, 1)
s = open_session(Path("models/challenger.onnx"))


def mae(frame) -> np.ndarray:
    return np.abs(df["duration_min"].to_numpy() - predict(s, frame[ALL].to_numpy(dtype=np.float32)))


ok = mae(df)
utc = df.copy()
utc["hour"] = (utc["hour"] - 3) % 24  # 30 березня Київ живе за UTC+3
bad = mae(utc)
rush = df["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
meters = df.copy()
meters["distance_km"] *= 1000
print(f"година за Києвом:            MAE {ok.mean():.3f} хв, у годину пік {ok[rush].mean():.3f}")
print(f"година за UTC:               MAE {bad.mean():.3f} хв, у годину пік {bad[rush].mean():.3f}; HTTP-помилок немає")
print(f"відстань у метрах:           MAE {mae(meters).mean():.3f} хв; Pydantic відхилив би {np.mean(meters['distance_km'] > 30):.1%} запитів")
print(f"розкид помилки однієї поїздки: {ok.std():.2f} хв")
no_hub = df.copy()
no_hub["is_hub"] = 0.0
hub = df["is_hub"].to_numpy() == 1
print(f"немає ознаки is_hub:         MAE {mae(no_hub).mean():.3f} хв, на вузлових станціях {mae(no_hub)[hub].mean():.3f} замість {ok[hub].mean():.3f}")
