"""Lecture 02 Live Demo: Quarantine DLQ + Strictly Causal Point-in-Time Features."""
import numpy as np
from bikepulse.data import generate_bikepulse_trips

def main() -> None:
    df = generate_bikepulse_trips(n_rows=5000, seed=42, inject_defects=True)
    valid = (df["distance_km"] > 0) & (df["duration_min"] <= 90.0)
    clean, dlq = df[valid].copy(), df[~valid].copy()
    print(f"Total={len(df)} | Clean={len(clean)} | Quarantine DLQ={len(dlq)} ({len(dlq)/len(df):.2%})")
    # Causal shift(1) Bayesian smoothing per station
    m, g_prior = 10.0, float(clean["duration_min"].mean())
    clean = clean.sort_values("pickup_ts")
    past_sum = clean.groupby("station_id")["duration_min"].cumsum() - clean["duration_min"]
    past_cnt = clean.groupby("station_id").cumcount()
    clean["station_bayesian_eta"] = (past_sum + m * g_prior) / (past_cnt + m)
    print(clean[["pickup_ts", "station_id", "duration_min", "station_bayesian_eta"]].head(6).to_string(index=False))

if __name__ == "__main__":
    main()
