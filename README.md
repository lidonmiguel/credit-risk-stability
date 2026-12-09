# Credit Risk Model Stability — Governed Scoring Platform

> Plataforma de *credit scoring* de extremo a extremo construida sobre la competición
> [Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability)
> de Kaggle. El objetivo no es solo maximizar el Gini, sino entregar un modelo **estable en el tiempo,
> calibrado, explicable y monitorizable**, como exigiría un banco en producción.

![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)

---

## 1. Problema de negocio

Una entidad de crédito al consumo quiere conceder préstamos a clientes con poco o ningún historial
crediticio. El modelo debe:

1. Estimar la **probabilidad de impago (PD)** de cada solicitud.
2. Mantener su capacidad discriminante **semana a semana** (la métrica oficial penaliza la degradación).
3. Justificar cada denegación con **reason codes** (requisito habitual en crédito y bajo el AI Act, donde el
   scoring de solvencia es un uso de alto riesgo).
4. Ser **monitorizable**: detectar *drift* de población (PSI/CSI) y disparar reentrenamientos.

## 2. Métrica oficial

```
gini_w      = 2 · AUC_w − 1                    (por cada semana WEEK_NUM)
a, b        = regresión lineal de gini_w sobre w
stability   = mean(gini_w) + 88 · min(0, a) − 0.5 · std(residuos)
```

Implementada y testeada en [`src/credit_risk/evaluation/metrics.py`](src/credit_risk/evaluation/metrics.py).

## 3. Arquitectura

```
 raw parquet (depth 0/1/2)
        │
        ▼
 data/aggregate.py ──► features/build.py ──► data/split.py (temporal, por semana)
                                                   │
                     ┌─────────────────────────────┼──────────────────────────────┐
                     ▼                             ▼                              ▼
            models/scorecard.py           models/gbdt.py                 models/nn.py (opcional)
            (WoE + logística)             (LightGBM monotónico)          (MLP PyTorch)
                     └──────────────┬──────────────┴──────────────────────────────┘
                                    ▼
                     models/calibration.py  (isotónica / Platt → PD → score)
                                    │
        ┌───────────────────────────┼─────────────────────────────┐
        ▼                           ▼                             ▼
 evaluation/ (Gini, KS,     explain/reason_codes.py        monitoring/drift_report.py
 stability, fairness)       (SHAP → top-k motivos)         (PSI / CSI semanales)
                                    │
                                    ▼
                     MLflow Registry (champion / challenger)
                                    │
                                    ▼
                     serving/api.py  (FastAPI · /score · /health)
```

## 4. Estructura del repositorio

```
credit-risk-stability/
├── configs/                 # YAML de datos, features y modelos
├── data/                    # raw / interim / processed (ignorados por git)
├── docs/                    # model card, informe de validación, decisiones
├── notebooks/               # EDA y análisis (numerados, sin lógica de negocio)
├── reports/figures/         # gráficos exportados para README y docs
├── src/credit_risk/
│   ├── data/                # carga, agregación de tablas 1:N, split temporal
│   ├── features/            # feature engineering y WoE binning
│   ├── models/              # scorecard, GBDT, calibración, entrenamiento
│   ├── evaluation/          # métricas, estabilidad, fairness
│   ├── explain/             # reason codes con SHAP
│   ├── monitoring/          # PSI / CSI y reporte de drift
│   └── serving/             # API FastAPI
├── tests/                   # pytest (métricas, PSI, split, WoE)
├── docker/                  # imagen de inferencia
└── .github/workflows/       # CI: lint + tests
```

## 5. Quickstart

```bash
# 1. Entorno
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,gbdt,serving,tracking,explain]"

# 2. Datos (requiere credenciales de Kaggle)
make data

# 3. Pipeline completo
make features
make eda                      # notebooks → reports/ (incluye reports/feature_stability.csv)
make select                   # artifacts/features_strict_{scorecard,gbdt}.json (ADR-006)
make train MODEL=lgbm         # o MODEL=scorecard; usa la lista de features del artefacto
make evaluate
make drift

# 4. Servir el modelo champion
make serve                    # http://localhost:8000/docs
```

## 6. Resultados

| Modelo | AUC valid | Gini estabilidad (valid) | Private LB | ECE | Notas |
|---|---|---|---|---|---|
| Scorecard WoE + logística | — | — | — | — | Baseline interpretable |
| LightGBM monotónico | — | — | — | — | Champion candidato |
| LightGBM + calibración | — | — | — | — | |
| Ensemble | — | — | — | — | |

> Rellena esta tabla a medida que avances. Incluye siempre la **puntuación en el leaderboard privado**
> (envío tardío) para dar una referencia objetiva.

## 7. Plan de trabajo (6 semanas)

| Semana | Entregable |
|---|---|
| 1 | Descarga, EDA (`01_eda.ipynb`), agregación de tablas depth 1/2, split temporal |
| 2 | Baseline scorecard (WoE/IV) + métrica oficial + tests |
| 3 | LightGBM con restricciones de monotonía, tuning con validación temporal, MLflow |
| 4 | Calibración, conversión PD→score, reason codes SHAP, análisis de fairness |
| 5 | Monitorización PSI/CSI, simulación champion/challenger, envío tardío a Kaggle |
| 6 | API + Docker, model card, informe de validación, pulido del README |

## 8. Documentación

- [Model card](docs/model_card.md)
- [Informe de validación](docs/validation_report.md)
- [Registro de decisiones](docs/decisions.md)

## 9. Licencia y datos

Código bajo licencia MIT. Los datos pertenecen a Home Credit y se rigen por las
[reglas de la competición](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules);
no se redistribuyen en este repositorio.
