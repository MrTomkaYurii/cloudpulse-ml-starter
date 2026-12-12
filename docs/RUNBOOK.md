# Incident Runbook — CloudPulse ML Platform (`v1.0`)

Інструкція для on-call ML-інженера при production-інцидентах.

## Інцидент 1: Спрацював Drift Alert (`PSI >= 0.25` або `DomainClf AUC >= 0.65`)
1. Переглянути `artifacts/drift_report.json` та графік `reports/figures/v08_drift_diagnostics.png`.
2. Запустити `AI Drift Incident Copilot` (`analyze_drift_incident`) для первинного root-cause аналізу.
3. Перевірити `data/quarantine/*_validation_report.json` — переконатися, що це не upstream-баг у даних (наприклад, зміна миль на кілометри).
4. Якщо дані валідні — дозволити/запустити `uv run cloudpulse run-ct` (4-критеріальний Statistical Promotion Gate захистить `@champion` від деградації).

## Інцидент 2: Порушення Latency SLA (`Single P95 > 15 ms`)
1. Перевірити `GET /metrics` → `cloudpulse_request_latency_seconds` та `feature_lookup_ms`.
2. Якщо виріс `feature_lookup_ms` — перевірити з'єднання з Neon PostgreSQL і стан TTL-кешу (перемкнути на локальний кеш/fallback).
3. Якщо виріс інференс — перевірити, чи не вимкнений ONNX Runtime і чи не запущено важкий `challenger` у синхронному режимі.

## Інцидент 3: Помилки в Canary-релізі або SRM (`srm_detected = true`)
1. Негайно перемкнути змінну середовища `ROUTING_MODE=single` (100% трафіку на `@champion`, zero-downtime).
2. Перевірити `/ab-report` для діагностики причин SRM (кешування CDN, баги в `client_id`).

## Інцидент 4: Екстрений відкат моделі (Emergency Rollback)
1. В MLflow Model Registry перемкнути аліас `@champion` на версію, позначену аліасом `@rollback`.
2. Перезапустити контейнер (або переключити `CLOUDPULSE_ONNX_PATH` на попередній артефакт у GHCR `:previous-sha`) та прогнати `scripts/smoke_test_live.py`.
