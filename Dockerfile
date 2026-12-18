# TODO (Lab05): напишіть багатоетапний Dockerfile.
# Вимоги:
#   1. етап builder: образ з uv, залежності за uv.lock без dev-груп;
#   2. етап runtime: python:3.12-slim, лише .venv, src, artifacts, configs;
#   3. непривілейований користувач з UID 1000;
#   4. порт 7860, HEALTHCHECK на /health;
#   5. запуск uvicorn cloudpulse.serving.app:app.
#   Розмір образу менший за 1 ГБ.
