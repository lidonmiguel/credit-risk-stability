.PHONY: install data eda features stability select train tune ablate evaluate drift register kaggle serve test lint format clean

MODEL ?= lgbm
RUN ?= lgbm_champion_strict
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

# Dataset de features por lotes de case_id → data/processed/{split}_features_{modo}/part-*.parquet
features:
	credit-risk features --config $(CONFIG)

# Estabilidad de las variables agregadas (depth 1/2) → reports/feature_stability_agg.csv
stability:
	credit-risk stability --config $(CONFIG)

# Listas de features por modelo (ADR-006): lee reports/feature_stability.csv (make eda) y
# reports/feature_stability_agg.csv (make stability) y escribe
# artifacts/features_{modo}_{modelo}.json, que train consume tal cual
select:
	credit-risk select-features --config $(CONFIG)

train:
	credit-risk train --config $(CONFIG) --model configs/model_$(MODEL).yaml

# Optuna (≤ 50 trials) sobre los folds temporales; escribe configs/model_lgbm_tuned.yaml
tune:
	credit-risk tune --config $(CONFIG) --model configs/model_lgbm.yaml

# Ablación pre-registrada (ADR-005, configs/ablation.yaml) sobre el modelo ajustado
ablate:
	credit-risk ablate --config $(CONFIG) --model configs/model_lgbm_tuned.yaml

# Informe semanal (ADR-010) → reports/monitoring/: drift (sin etiqueta) y evaluate (con
# impago observado: Gini, O/E global, por sexo y edad, recalibración en ventana móvil)
evaluate:
	credit-risk evaluate --config $(CONFIG) --run $(RUN)

drift:
	credit-risk drift --config $(CONFIG) --run $(RUN)

# Registro MLflow con alias (configs/registry.yaml): champion y challengers
register:
	credit-risk register --config $(CONFIG)

# Envío tardío a Kaggle: dataset privado + notebook en kaggle/build/ (no sube nada)
kaggle:
	python scripts/build_kaggle_bundle.py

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
