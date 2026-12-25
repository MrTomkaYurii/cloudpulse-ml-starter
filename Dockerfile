# Етап 1: тут є uv і можна збирати пакети. У фінальний образ цей етап не потрапить.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group serving

# Етап 2: лише Python, потрібні бібліотеки, код і дві моделі.
FROM python:3.12-slim-bookworm
RUN useradd --uid 1000 --create-home app
WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY src/bikepulse/__init__.py src/bikepulse/
COPY src/bikepulse/serving src/bikepulse/serving
COPY models/*.onnx models/*.json models/
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1
ARG GIT_SHA=local
ENV GIT_SHA=$GIT_SHA
USER 1000
EXPOSE 7860
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/health', timeout=2)"
CMD ["uvicorn", "bikepulse.serving.app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
