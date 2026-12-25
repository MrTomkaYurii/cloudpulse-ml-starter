"""Lecture 07 Live Demo: Behavioral CheckList (MFT, INV, DIR) for BikePulse."""
import lightgbm as lgb, pandas as pd
from bikepulse.data import generate_bikepulse_trips

def main() -> None:
    df = generate_bikepulse_trips(n_rows=4000, seed=42, inject_defects=False)
    feats = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
    m = lgb.LGBMRegressor(n_estimators=80, random_state=42, verbose=-1).fit(df[feats], df["duration_min"])
    short_p = float(m.predict(pd.DataFrame([[5, 0, 1.5, 14, 0, 18.0]], columns=feats))[0])
    long_p = float(m.predict(pd.DataFrame([[5, 0, 9.0, 14, 0, 18.0]], columns=feats))[0])
    assert long_p > short_p, "DIR failed!"
    print(f"CheckList DIR PASS: 1.5km -> {short_p:.2f} min < 9.0km -> {long_p:.2f} min")

if __name__ == "__main__":
    main()
