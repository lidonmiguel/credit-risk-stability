.PHONY: install data features train evaluate drift serve test lint format clean

MODEL ?= lgbm
CONFIG ?= configs/base.yaml
COMPETITION = home-credit-credit-risk-model-stability

install:
	pip install -e ".[dev,gbdt,serving,tracking,explain,viz]"
	pre-commit install

data:
	mkdir -p data/raw
	kaggle competitions download -c $(COMPETITION) -p data/raw
	unzip -o data/raw/$(COMPETITION).zip -d data/raw

features:
	credit-risk features --config $(CONFIG)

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
