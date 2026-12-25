"""Лекція 3, історія: три файли моделей і три числа з чату. Яка модель найкраща?"""
import pickle
from pathlib import Path

import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.model_selection import train_test_split

from bikepulse.data import generate_bikepulse_trips

FEATURES = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]


def main() -> None:
    df = generate_bikepulse_trips(n_rows=6000, seed=42, inject_defects=False)
    past, future = df.iloc[:4800], df.iloc[4800:]
    fit = lambda d, **p: lgb.LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, **p).fit(d[FEATURES], d["duration_min"])
    score = lambda m, d: rmse(d["duration_min"], m.predict(d[FEATURES]))

    big = fit(past, n_estimators=600, num_leaves=63)            # перевірили на тих самих даних
    a, b = train_test_split(past, test_size=0.2, random_state=1)
    mixed = fit(a, n_estimators=300, num_leaves=31)             # перевірили на перемішаних
    honest = fit(past.iloc[:3600], n_estimators=80, num_leaves=12)  # перевірили на пізніших
    folder = Path("models_chaos")
    folder.mkdir(exist_ok=True)
    print(f"{'файл':24s}{'число з чату':>14s}{'на майбутньому':>18s}")
    for name, m, said in [("model_final.pkl", big, score(big, past)), ("model_final2.pkl", mixed, score(mixed, b)),
                          ("model_best_NEW.pkl", honest, score(honest, past.iloc[3600:]))]:
        (folder / name).write_bytes(pickle.dumps(m))
        print(f"{name:24s}{said:11.2f} хв{score(m, future):15.2f} хв")


if __name__ == "__main__":
    main()
