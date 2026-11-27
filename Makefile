.PHONY: install lint format typecheck test check run up down logs eval-download eval-ocr eval-extract

install:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src scripts tests eval

test:
	uv run pytest

check: lint typecheck test

run:
	uv run uvicorn docextract.main:create_app --factory --reload

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

eval-download:
	uv run python eval/download_dataset.py

eval-ocr:
	uv run python eval/ocr_eval.py

eval-extract:
	uv run python eval/extraction_eval.py
