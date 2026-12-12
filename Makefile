.PHONY: setup lint format test train evaluate clean

setup:
	uv sync

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy src/cloudpulse

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

test:
	uv run pytest -v --cov=cloudpulse --cov-report=term-missing

train:
	uv run cloudpulse train --config configs/base.yaml

evaluate:
	uv run cloudpulse evaluate --config configs/base.yaml

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
