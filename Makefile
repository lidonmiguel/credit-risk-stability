.PHONY: install data eda features select train evaluate drift serve test lint format clean

MODEL ?= lgbm
CONFIG ?= configs/base.yaml

install:
	pip install -e ".[dev,gbdt,serving,tracking,explain,viz]"
	pre-commit install

data:
	credit-risk download

# EDA reproducible: ejecuta los notebooks desde cero y deja la versión con salidas en
# reports/notebooks/ (HTML, ignorado por git; en git los notebooks van sin salidas)
EDA_NOTEBOOKS ?= notebooks/01_eda.ipynb notebooks/02_temporal_drift.ipynb
eda:
	python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=3600 \
		--output-dir reports/notebooks $(EDA_NOTEBOOKS)

features:
	credit-risk features --config $(CONFIG)

# Listas de features por modelo (ADR-006): lee reports/feature_stability.csv (make eda) y
# escribe artifacts/features_{modo}_{modelo}.json, que train consume tal cual
select:
	credit-risk select-features --config $(CONFIG)

train:
	credit-risk train --config $(CONFIG) --model configs/model_$(MODEL).yaml

evaluate:
	credit-risk evaluate --config $(CONFIG)

drift:
	credit-risk drift --config $(CONFIG)

serve:
	uvicorn credit_risk.serving.api:app --reload --port 8000

test:
	pytest --cov=credit_risk --cov-report=term-missing

lint:
	ruff check src tests
	mypy src

format:
	ruff format src tests
	ruff check --fix src tests

clean:
	rm -rf data/interim/* data/processed/* .pytest_cache .ruff_cache .mypy_cache mlruns
