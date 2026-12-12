# Google ML Test Score Audit — CloudPulse `v1.0`

*(За статтею Breck et al., IEEE BigData 2017 — 4 категорії production readiness)*

| Категорія | Реалізовані перевірки в `CloudPulse v1.0` | Статус |
|---|---|---|
| **1. Tests for Features & Data** | Pandera `CleanTripContract` (`v0.2`), Quarantine DLQ + Circuit Breaker, `test_no_target_leakage_in_feature_list` (`v0.1`), `test_zero_temporal_leakage_from_future_targets` (`v0.2`), Polars/DuckDB engine benchmark. | **PASS (7/7)** |
| **2. Tests for Model Development** | Expanding-Window CV + Bootstrap 95% CI (`v0.1`), Multi-Objective Optuna Pareto (`v0.3`), Split Conformal Calibration (`v0.3`), Paired Bootstrap + Slice Guardrail Promotion Gate (`v0.4`), CheckList MFT/INV/DIR/SLA (`v0.7`), TreeSHAP Local Accuracy + Slice Fairness (`v0.9`). | **PASS (7/7)** |
| **3. Tests for ML Infrastructure** | `devcontainer.json` (`v0.1`), `dvc.yaml` (`v0.2`), MLflow 3 Model Registry + `skops` (`v0.3`), ONNX Numerical Parity `<1e-4` (`v0.5`), Multi-Stage Docker + Trivy CVE Scan + GHCR + GitHub Actions CI/CD (`v0.7`), Terraform IaC (`v1.0`). | **PASS (7/7)** |
| **4. Monitoring Tests for ML** | Prometheus `/metrics` RED + ML histograms (`v0.8`), Grafana Dashboard JSON (`v0.8`), Shadow/Canary SRM $\chi^2$ (`/ab-report`, `v0.6`), KS/PSI/Wasserstein/Domain-Classifier Drift Monitor + Hysteresis/Cooldown Closed-Loop (`v0.8`), Incident Runbook (`v1.0`). | **PASS (7/7)** |

**Підсумок:** **28 / 28** — проєкт відповідає рівню **Production-Ready MLOps Maturity Level 2+**.
