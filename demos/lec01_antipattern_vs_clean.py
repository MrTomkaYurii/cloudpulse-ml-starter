"""Lecture 01 Live Demo: Broken Notebook Anti-Pattern vs Clean Modular ML + Time-Based CV & SLA."""
from __future__ import annotations

import pathlib
import time
import lightgbm as lgb
import matplotlib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from bikepulse.config import BikeDataConfig
from bikepulse.data import generate_bikepulse_trips

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def bootstrap_rmse_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sq = (y_true - y_pred) ** 2
    idx = rng.integers(0, len(sq), size=(n_boot, len(sq)))
    rmses = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.percentile(rmses, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def main() -> None:
    cfg = BikeDataConfig()
    df_raw = generate_bikepulse_trips(n_rows=cfg.n_trips, seed=cfg.seed, inject_defects=True)

    # 1. Clean data according to Pydantic Fail-Fast bounds
    df_clean = df_raw[
        (df_raw["duration_min"] >= cfg.min_duration_min)
        & (df_raw["duration_min"] <= cfg.max_duration_min)
        & (df_raw["distance_km"] > 0.0)
    ].reset_index(drop=True)

    feats = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
    feats_leak = feats + ["total_fee_uah"]

    # Honest Out-of-Time split (first 80% -> last 20%)
    cut = int(0.80 * len(df_clean))
    tr, va = df_clean.iloc[:cut], df_clean.iloc[cut:]

    # Scenario A: Broken Notebook #1 — Target Leakage (total_fee_uah)
    m_leak = lgb.LGBMRegressor(n_estimators=120, random_state=cfg.seed, verbose=-1).fit(tr[feats_leak], tr["duration_min"])
    rmse_leak = root_mean_squared_error(va["duration_min"], m_leak.predict(va[feats_leak]))

    # Scenario B: Broken Notebook #2 — Random Split (Temporal Leakage)
    x_rtr, x_rva, y_rtr, y_rva = train_test_split(df_clean[feats], df_clean["duration_min"], test_size=0.2, random_state=cfg.seed)
    m_rand = lgb.LGBMRegressor(n_estimators=120, random_state=cfg.seed, verbose=-1).fit(x_rtr, y_rtr)
    rmse_rand = root_mean_squared_error(y_rva, m_rand.predict(x_rva))

    # Scenario C: Broken Notebook #3 — Uncleaned Outliers
    cut_raw = int(0.80 * len(df_raw))
    m_raw = lgb.LGBMRegressor(n_estimators=120, random_state=cfg.seed, verbose=-1).fit(df_raw.iloc[:cut_raw][feats], df_raw.iloc[:cut_raw]["duration_min"])
    rmse_raw = root_mean_squared_error(va["duration_min"], m_raw.predict(va[feats]))

    # Honest Benchmark: Dummy vs Ridge vs LightGBM on OOT split
    models = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=10.0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=120, num_leaves=31, random_state=cfg.seed, verbose=-1),
    }

    print("=== BIKEPULSE LECTURE 01: DEFECT AUDIT ===")
    print(f"Raw rows: {len(df_raw):,} | Clean rows: {len(df_clean):,} | Filtered: {len(df_raw)-len(df_clean)}")
    print(f"[DEFECT 1] Target Leakage (total_fee_uah) RMSE : {rmse_leak:.4f} min  <-- FAKE!")
    print(f"[DEFECT 2] Random Split (Temporal Leak)   RMSE : {rmse_rand:.4f} min  <-- OPTIMISTIC!")
    print(f"[DEFECT 3] Uncleaned Outliers (240 min)   RMSE : {rmse_raw:.4f} min  <-- BROKEN!")

    print("\n=== HONEST OUT-OF-TIME (OOT) MODEL BENCHMARK ===")
    bench_rows = []
    for name, mdl in models.items():
        mdl.fit(tr[feats], tr["duration_min"])
        pred = mdl.predict(va[feats])
        rmse = root_mean_squared_error(va["duration_min"], pred)
        mae = mean_absolute_error(va["duration_min"], pred)
        ci_lo, ci_hi = bootstrap_rmse_ci(va["duration_min"].to_numpy(), pred, seed=cfg.seed)
        hub_mask = va["is_hub"].to_numpy() == 1.0
        hub_rmse = root_mean_squared_error(va["duration_min"].to_numpy()[hub_mask], pred[hub_mask])

        # Single-request latency P95
        x_one = va[feats].iloc[:1]
        _ = mdl.predict(x_one)
        lats = []
        for _ in range(150):
            t0 = time.perf_counter()
            _ = mdl.predict(x_one)
            lats.append((time.perf_counter() - t0) * 1000.0)
        p95_ms = float(np.percentile(lats, 95))
        sla = "PASS" if p95_ms <= cfg.sla_p95_ms else "FAIL"
        bench_rows.append((name, rmse, ci_lo, ci_hi, mae, hub_rmse, p95_ms, sla))
        print(f"{name:10s} | OOT RMSE={rmse:.4f} [{ci_lo:.4f}; {ci_hi:.4f}] | MAE={mae:.4f} | Hub RMSE={hub_rmse:.4f} | P95={p95_ms:.3f}ms ({sla})")

    # Save crisp 2-panel lecture chart
    fig_dir = pathlib.Path("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=220)

    labels_d = ["Target Leakage\n(FAKE!)", "Random Split\n(Optimistic)", "Honest OOT\n(LightGBM)", "Uncleaned\nOutliers"]
    vals_d = [rmse_leak, rmse_rand, bench_rows[-1][1], rmse_raw]
    colors_d = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd"]
    bars = ax1.bar(labels_d, vals_d, color=colors_d, edgecolor="#222")
    ax1.set_title("Аудит дефектів ML-ноутбука (BikePulse)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Validation RMSE (хв)", fontsize=11)
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals_d):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10)

    names_m = [r[0] for r in bench_rows]
    rmses_m = [r[1] for r in bench_rows]
    hubs_m = [r[5] for r in bench_rows]
    x = np.arange(len(names_m))
    w = 0.35
    ax2.bar(x - w / 2, rmses_m, w, label="Global OOT RMSE", color="#1f77b4")
    ax2.bar(x + w / 2, hubs_m, w, label="Hub Stations Slice RMSE", color="#e377c2")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names_m, fontsize=10)
    ax2.set_title("Чесний OOT бенчмарк: Global vs Hub Slice", fontsize=12, fontweight="bold")
    ax2.set_ylabel("RMSE (хв)", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png = fig_dir / "lec01_bikepulse_audit.png"
    plt.savefig(out_png)
    print(f"\nSAVED_CHART: {out_png.resolve()}")


if __name__ == "__main__":
    main()
