.PHONY: install train train-cv predict run dev docker-build docker-up docker-down lint format test

install:
	uv sync

train:
	PYTHONPATH=. uv run python -m src.training.training

train-cv:
	PYTHONPATH=. uv run python -m src.training.train_cv_thresholds $(ARGS)

predict:
	PYTHONPATH=. uv run python -m src.predict_rnc_test $(ARGS)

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