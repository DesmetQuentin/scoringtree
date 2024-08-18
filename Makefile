.PHONY: style style-check type-check pre-commit-check

style:
	isort .
	black .

style-check:
	flake8 --config=.flake8

type-check:
	mypy

pre-commit-check:
	pre-commit run --all-files
