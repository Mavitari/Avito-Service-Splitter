.PHONY: install train feature-importance threshold-grid run dev docker-build docker-up docker-down lint format

install:
	uv sync

train:
	PYTHONPATH=. uv run python src/training.py

# По умолчанию CV на train. Пример: ARGS="--single-val" или ARGS="--cv-folds 5 --workers 8"
feature-importance:
	PYTHONPATH=. uv run python -m src.feature_importance_run $(ARGS)

# Параллельный перебор gate_low/gate_high/split_thr (нужен make train). ARGS="--split val --workers 8"
threshold-grid:
	PYTHONPATH=. uv run python -m src.threshold_grid_search $(ARGS)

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