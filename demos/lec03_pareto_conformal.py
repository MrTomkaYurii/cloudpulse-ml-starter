"""Lecture 03 Live Demo: Split Conformal Prediction finite-sample guarantee."""
import math

import lightgbm as lgb
import numpy as np

from bikepulse.data import generate_bikepulse_trips


def main() -> None:
    df = generate_bikepulse_trips(n_rows=6000, seed=42, inject_defects=False)
    feats = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
    tr, cal, te = df.iloc[:3600], df.iloc[3600:4800], df.iloc[4800:]
    m = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1).fit(tr[feats], tr["duration_min"])
    scores = np.abs(cal["duration_min"].to_numpy() - m.predict(cal[feats]))
    alpha = 0.10
    n = len(scores)
    q_level = min(math.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(scores, q_level, method="higher"))
    y_hat_te = m.predict(te[feats])
    cov = float(np.mean(np.abs(te["duration_min"].to_numpy() - y_hat_te) <= q_hat))
    print(f"Split Conformal (target=90%): n_cal={n}, q_hat=+-{q_hat:.3f} min, empirical test coverage={cov:.2%}")

if __name__ == "__main__":
    main()
