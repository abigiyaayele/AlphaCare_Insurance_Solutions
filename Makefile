PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup pipeline audit score test lint dashboard clean

setup:
	$(PYTHON) -m venv .venv
	$(BIN)/pip install --quiet --upgrade pip
	$(BIN)/pip install --quiet -c requirements.lock -e ".[dev,dashboard]"

pipeline:
	$(BIN)/alphacare run

audit:
	$(BIN)/alphacare audit-2024

score:
	$(BIN)/alphacare score examples/new_cars.csv

test:
	$(BIN)/pytest --cov=alphacare --cov-report=term

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

dashboard:
	$(BIN)/streamlit run dashboard.py

clean:
	rm -rf data models
