"""Лекція 3: чотири способи побудувати межі й три типові помилки. Без MLflow, до хвилини."""
import lightgbm as lgb
import numpy as np

from bikepulse.conformal import adaptive_half_widths, conformal_quantile, coverage, group_quantiles
from bikepulse.data import generate_bikepulse_trips

FEATURES = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
BEST = {"n_estimators": 437, "num_leaves": 7, "learning_rate": 0.05221818641025601}
ALPHA = 0.10


def model(**extra) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**BEST, **extra, random_state=42, n_jobs=1, verbose=-1)


def main() -> None:
    df = generate_bikepulse_trips(n_rows=6000, seed=42, inject_defects=False)
    tr, cal, te = df.iloc[:3000], df.iloc[3600:4800], df.iloc[4800:]
    y = "duration_min"
    m = model().fit(tr[FEATURES], tr[y])
    r_tr, r_cal, r_te = (d[y].to_numpy() - m.predict(d[FEATURES]) for d in (tr, cal, te))
    s, long_cal, long_te = np.abs(r_cal), cal.distance_km.to_numpy() >= 6, te.distance_km.to_numpy() >= 6

    def row(name: str, half: np.ndarray, hit: np.ndarray) -> None:
        print(f"  {name:30s}±{half.mean():.2f} хв   усі {hit.mean():6.1%}   довгі {hit[long_te].mean():6.1%}")

    print("1. Чотири способи, ціль 90%")
    q = conformal_quantile(s, ALPHA)
    h = np.full(len(te), q)
    row("одна межа для всіх", h, np.abs(r_te) <= h)
    g = group_quantiles(s, long_cal.astype(int), ALPHA)
    h = np.where(long_te, g[1], g[0])
    row("межа для кожної групи", h, np.abs(r_te) <= h)
    lo, hi = (model(objective="quantile", alpha=a).fit(tr[FEATURES], tr[y]) for a in (ALPHA / 2, 1 - ALPHA / 2))
    c = np.maximum(lo.predict(cal[FEATURES]) - cal[y], cal[y] - hi.predict(cal[FEATURES])).to_numpy()
    qc = conformal_quantile(c, ALPHA)
    a, b, t = lo.predict(te[FEATURES]) - qc, hi.predict(te[FEATURES]) + qc, te[y].to_numpy()
    row("CQR: дві квантильні моделі", (b - a) / 2, (a <= t) & (t <= b))
    raw = np.mean((a + qc <= t) & (t <= b - qc))
    print(f"    без калібрування ті самі дві моделі дали б {raw:.1%}, поправка {qc:+.2f} хв")
    h = adaptive_half_widths(s, np.abs(r_te), ALPHA)
    row("межа, що підлаштовується", h, np.abs(r_te) <= h)

    print("2. Що буде, якщо помилитися")
    bad = conformal_quantile(np.abs(r_tr), ALPHA)
    print(f"  калібрували на навчальних даних ±{bad:.2f} хв, потрапило {coverage(r_te, bad):.1%} замість 90%")
    pool, rng, res = np.abs(np.r_[r_cal, r_te]), np.random.default_rng(0), []
    for _ in range(500):
        p = rng.permutation(pool)
        res.append(np.mean(p[1200:] <= conformal_quantile(p[:1200], ALPHA)))
    print(f"  ті самі поїздки, але перемішані: {np.mean(res):.1%} (так вийшло б без зміни в часі)")
    small = [np.mean(p[30:] <= conformal_quantile(p[:30], ALPHA)) for p in (rng.permutation(pool) for _ in range(2000))]
    print(f"  лише 30 поїздок для калібрування: від {np.quantile(small, .05):.0%} до {np.quantile(small, .95):.0%}")

    print("3. Куди помиляємося")
    up, down = np.mean(r_te > q), np.mean(r_te < -q)
    print(f"  довше, ніж обіцяли: {up:.1%}; швидше, ніж обіцяли: {down:.1%}")
    for n, k in (("довгі", long_te), ("решта", ~long_te)):
        print(f"  {n}: середня помилка {r_te[k].mean():+.2f} хв, розкид {r_te[k].std():.2f} хв, поїздок {k.sum()}")
    print(f"  довгих серед навчальних: {(tr.distance_km >= 6).mean():.1%}")

    print("4. np.quantile і наша формула, приклад з n = 9, ціль 80%")
    ex = np.array([0.8, 2.7, 0.4, 3.8, 1.1, 1.5, 4.1, 1.9, 2.3])
    print(f"  формула {conformal_quantile(ex, .2)}, higher {np.quantile(ex, 8 / 9, method='higher')}, inverted_cdf {np.quantile(ex, 8 / 9, method='inverted_cdf')}")


if __name__ == "__main__":
    main()
