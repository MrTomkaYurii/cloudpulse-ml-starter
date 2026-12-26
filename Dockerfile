# TODO (Lab05): напишіть багатоетапний Dockerfile.
# Вимоги:
#   1. етап builder: образ з uv, залежності за uv.lock без dev-груп;
#   2. етап runtime: python:3.12-slim, лише .venv, src, artifacts, configs;
#   3. непривілейований користувач з UID 1000;
#   4. порт 7860, HEALTHCHECK на /health;
#   5. запуск uvicorn cloudpulse.serving.app:app на 0.0.0.0;
#   6. у runtime встановлено libgomp1 (потрібна LightGBM, у slim-образі її немає);
#   7. користувач має право запису в /app (там створюється локальна база SQLite).
#   CONTENT SIZE образу (docker images) менший за 600 МБ. DISK USAGE більший: це розпаковані файли.
