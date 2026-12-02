.PHONY: env test lint fmt smoke clean

env:
	uv pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

fmt:
	ruff format .
	ruff check --fix .

smoke:
	python scripts/smoke_numba.py

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -name __pycache__ -type d -print0 | xargs -0 rm -rf
