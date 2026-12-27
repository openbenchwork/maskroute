.PHONY: reports gate test test-offline lint build

reports:
	uv run python experiments/run_all.py

gate:
	uv run python experiments/check_gate.py

test:
	uv run pytest -q

test-offline:
	uv run pytest -q -m "not live"

lint:
	uv run ruff check .

build:
	uv build
