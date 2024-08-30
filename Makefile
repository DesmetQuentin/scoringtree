.PHONY: test lint format check

test:
	pytest

lint:
	black --check .
	isort --check-only .
	flake8 .
	mypy --install-types .

format:
	black .
	isort .

check: lint test

pre-commit:
	pre-commit run --all-files
