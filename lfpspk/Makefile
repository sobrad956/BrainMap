.PHONY: setup test lint

UV := $(shell command -v uv 2>/dev/null)
PY ?= python3

setup:
	@test -d .git || git init
ifdef UV
	uv sync --extra dev
	uv run pre-commit install
else
	$(PY) -m venv .venv
	.venv/bin/python -m pip install -U pip
	.venv/bin/python -m pip install -e ".[dev]"
	.venv/bin/pre-commit install
endif

test:
ifdef UV
	uv run pytest
else
	.venv/bin/pytest
endif

lint:
ifdef UV
	uv run ruff check lfpspk tests
	uv run ruff format --check lfpspk tests
else
	.venv/bin/ruff check lfpspk tests
	.venv/bin/ruff format --check lfpspk tests
endif
