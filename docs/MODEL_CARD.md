# Model Card — `cloudpulse-eta` (`v1.0`)

*(За стандартом Mitchell et al., FAccT 2019)*

## 1. Призначення моделі (Model Details & Intended Use)
- **Назва / Версія:** `cloudpulse-eta` (`v1.0`, ONNX Runtime float32, 711 KB)
- **Архітектура:** LightGBM Regressor (Pareto-оптимізований через NSGA-II Optuna) + **Split Conformal Prediction** (90% гарантований інтервал невизначеності) + **Exact TreeSHAP** (`/explain`).
- **Призначення:** онлайн- та батч-прогнозування тривалості поїздки (ETA, хвилини) у реальному часі з моменту замовлення (`pickup`), із використанням 15 строго каузальних Point-in-Time ознак.
- **Заборонене використання (Out-of-Scope):** не використовувати для динамічного ціноутворення без окремої калібровки fairness або для міст поза межами NYC TLC без перенавчання.

## 2. Дані та Data Contracts
- **Джерело:** офіційні щомісячні датасети NYC TLC Yellow Taxi (`2024-01` → `2024-06`, ~3M рядків/міс).
- **Контракт якості (`CleanTripContract`):** сувора валідація Pandera, автоматичний карантин `2.58%` аномальних записів (`distance <= 0`, `speed > 100 mph`, `duration > 120 min`), Circuit Breaker при браку >15%.
- **Доказ відсутності leakage:** автоматичний тест `test_zero_temporal_leakage_from_future_targets` у CI.

## 3. Кількісні метрики еволюції (`v0.1` → `v1.0`)
| Реліз | Ключове покращення | OOT RMSE (хв) | Single P95 Latency |
|---|---|---:|---:|
| `v0.1` | Clean Baseline LightGBM (9 фіч) | `5.3480` | `9.343 ms` (Python) |
| `v0.2` | + Causal Point-in-Time Features (15 фіч) | `5.1657` (`-3.28%`) | `~9.0 ms` (Python) |
| `v0.3` | + Multi-Objective Optuna Pareto + Conformal | `5.0657` (Val) | `2.870 ms` (Python) |
| `v0.5` | + **ONNX Runtime Export** (`max_diff = 4.6e-5`) | `5.0657` | **`0.138 ms` (`22.18×`!)** |

## 4. Етичні ризики, Fairness та відомі обмеження
- **Географічна диспропорція (Slice Fairness Audit):** найвищий RMSE спостерігається на поїздках в аеропорти (`geo_airports_jfk_lga`, ~8.4 хв) проти нічних поїздок (~4.0 хв) через високу дисперсію заторів на під'їздах до JFK/LGA.
- **Мітигація:** видача **Split Conformal інтервалів** замість самого точкового прогнозу + локальне пояснення **TreeSHAP** + щотижневий моніторинг дрейфу (`PSI + Wasserstein + Domain Classifier`).
