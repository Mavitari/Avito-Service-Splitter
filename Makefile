.PHONY: install train run dev docker-build docker-up docker-down lint format

install:
	uv sync

train:
	PYTHONPATH=. uv run python src/training.py

run:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8002

dev:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8002 --reload

test:
	PYTHONPATH=. uv run python tests/test_e2e.py

docker-build:
	docker compose build

docker-up:
	docker compose up

docker-down:
	docker compose down

lint:
	uv run ruff check src/

format:
	uv run ruff format src/