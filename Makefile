PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
export PYTHONPATH := $(CURDIR):$(CURDIR)/src

.PHONY: venv install train test api dashboard latency docker-up docker-down lint clean

venv:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip setuptools wheel
	$(BIN)/pip install -r requirements.txt

install:
	@if [ -x "$(BIN)/pip" ]; then $(BIN)/pip install -r requirements.txt; else $(PYTHON) -m pip install -r requirements.txt; fi

train:
	$(BIN)/python -m train

test:
	$(BIN)/python -m pytest tests -q

api:
	$(BIN)/uvicorn api.main:app --host 0.0.0.0 --port 8000

dashboard:
	$(BIN)/streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0

latency:
	$(BIN)/python -m api.measure_latency

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf artifacts data/warehouse .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
