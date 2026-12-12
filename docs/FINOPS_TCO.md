# Cloud FinOps TCO Model — CloudPulse ML Platform (`v1.0`)

Порівняльний розрахунок щомісячної вартості володіння (Total Cost of Ownership) при міграції з безкоштовного навчального стеку (`$0/міс`) на **AWS** / **GCP** / **Azure** для трьох масштабів трафіку.

## 1. Моделювання TCO за масштабом трафіку

| Стаття витрат | 10k req/day (Стартап) | 1M req/day (~12 RPS, Бізнес) | 50M req/day (~580 RPS, Enterprise) |
|---|---:|---:|---:|
| **Storage (S3 / GCS, Parquet + Artifacts)** | `\$1` | `\$8` | `\$140` |
| **Monthly Training + HPO (Spot CPU/GPU)** | `\$2` | `\$15` | `\$180` |
| **Online Feature Store + Logs (Postgres/Redis)** | `\$0` (Neon Free) | `\$45` (RDS/Memorystore) | `\$650` (Cluster + Read Replicas) |
| **Serving (ONNX CPU Containers, Autoscaling)** | `\$0–\$8` (Serverless) | `\$90` (2× 2-vCPU App Runner/Cloud Run) | `\$1,950` (K8s/KServe HPA, 25–40 pods) |
| **Observability (Metrics + Logs + Drift)** | `\$0` (Grafana Free) | `\$35` | `\$420` |
| **AI Drift Copilot (Async LLM, ~500 calls/mo)** | `\$0–\$1` | `\$5` | `\$35` |
| **РАЗОМ (USD / місяць)** | **`\$3 – \$12`** | **`~\$198`** | **`~\$3,375`** |

## 2. Ключові FinOps-оптимізації, вже вбудовані в `CloudPulse`
1. **ONNX Runtime на CPU замість GPU (`22.18×` прискорення):** `0.138 ms` p95 дозволяє одному 2-vCPU контейнеру обслуговувати >1,000 RPS без жодного дорогого GPU-інстансу (економія **~85% serving-бюджету** порівняно з `ml.g5.xlarge` за ~\$730/міс).
2. **In-Memory TTL Cache для Online Feature Store:** зменшує кількість запитів до БД у >50×, дозволяючи обійтися базовим інстансом PostgreSQL.
3. **S3 Lifecycle Policies (Terraform `main.tf`):** автоматичний перехід старих Parquet у `STANDARD_IA` через 90 днів і видалення через 365 днів.
4. **Асинхронний LLM Copilot:** LLM викликається лише при інцидентах дрейфу, а не на кожен `/predict` запит.
