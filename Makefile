PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin
export PYTHONPATH := src

.PHONY: setup train test lint notebook drift api app docker

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -r requirements-dev.txt

train:
	$(BIN)/python -m car_price.train

test:
	$(BIN)/python -m pytest

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

notebook:
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb

drift:
	$(BIN)/python -m car_price.monitoring

api:
	$(BIN)/uvicorn car_price.api:app --port 8000

app:
	$(BIN)/streamlit run app/streamlit_app.py

docker:
	docker compose up --build --detach --wait
