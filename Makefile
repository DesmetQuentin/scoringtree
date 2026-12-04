.PHONY: install test lint format check build pre-commit

install:
	uv sync --all-extras

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

check: lint test

build:
	uv build

pre-commit:
	uv run pre-commit run --all-files
