.PHONY: install run dev docker-build docker-up docker-down

install:
	uv sync

run:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

dev:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker compose build

docker-up:
	docker compose up

docker-down:
	docker compose down