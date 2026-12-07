.PHONY: install test lint format check build docs docs-serve pre-commit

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

docs:
	uv run --group docs zensical build --clean --strict

docs-serve:
	uv run --group docs zensical serve

pre-commit:
	uv run pre-commit run --all-files
