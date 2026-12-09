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

## 3. Metodología

- **Validación temporal:** el desarrollo abarca las semanas 0–76 y el out-of-time las 77–91. Los
  folds son expansivos, con embargo (ADR-001). El OOT no interviene en ninguna decisión:
  selección, umbrales ni calibración.
- **Política anti-fuga `strict`:** cada registro de las tablas de profundidad se filtra por su
  propia fecha de evento frente a `date_decision`. `credit_bureau_a_2` se separa en registros de
  contratos activos y cerrados (ADR-005).
- **Selección por estabilidad (ADR-006):** reglas R0–R7, calculadas solo con el desarrollo. Cubren
  los proxies del calendario, la deriva de valores, la señal según el tipo de modelo, el efecto de
  la cobertura dentro de la semana y la redundancia. El resultado es un artefacto versionado,
  `artifacts/features_{modo}_{modelo}.json`.
- **Calibración:** se ajusta en las semanas 69–76 del desarrollo, ya con la tasa de impago
  post-COVID. La métrica oficial solo depende del orden; la calibración importa para el uso de la
  PD.
- **Validación fallida: detector de fuga por desfase de extracción.** El desfase entre la decisión
  y la extracción del buró sigue dos rampas anuales, con el reinicio en la semana 54. La prueba
  compara el salto de cada variable en ese reinicio con **34 cortes placebo**, y se validó antes de
  usarla:
  - **Control positivo:** en modo `competition` (que sí ve el futuro), ningún control del buró
    salta. La prueba no tiene potencia.
  - **Controles negativos:** 3 de 7 variables de la propia solicitud, que no pueden contener
    futuro, superan el umbral. La prueba no tiene especificidad, porque el reinicio coincide con
    el cambio de año.

  → **El detector no se usa para decidir.** Sus sospechosas solo se marcan para revisión, y
  pasan por la ablación de la semana 3 con un protocolo fijado de antemano (ADR-005). La defensa
  frente a la fuga es la política `strict`, que actúa sobre las fechas.

## 4. Arquitectura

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

## 5. Estructura del repositorio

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

## 6. Quickstart

```bash
# 1. Entorno
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,gbdt,serving,tracking,explain]"

# 2. Datos (requiere credenciales de Kaggle)
make data

# 3. Pipeline completo
make features                 # data/processed/train_features_strict/ (por lotes de case_id)
make eda                      # notebooks → reports/ (incluye reports/feature_stability.csv)
make stability                # reports/feature_stability_agg.csv (variables agregadas)
make select                   # artifacts/features_strict_{scorecard,gbdt}.json (ADR-006)
make train MODEL=scorecard    # o MODEL=lgbm; métricas en MLflow (sqlite:///mlflow.db) y reports/metrics/
make evaluate
make drift

# 4. Servir el modelo champion
make serve                    # http://localhost:8000/docs
```

## 7. Resultados

Modo `strict`, protocolo de ADR-007:
- **Modelo final:** entrenado en las semanas 10–66; embargo en 67–68.
- **Calibrador (Platt):** ajustado en las semanas 69–76 con los scores de ese mismo modelo.
- **OOT:** semanas 77–91, puntuadas con el modelo final y el calibrador.
- **Folds temporales:** las métricas OOF solo dan la varianza y sirven para los
  hiperparámetros.
- **Métricas:** la métrica oficial (`gini_stability`) solo depende del orden de los scores. El
  ECE y el O/E (impagos observados / esperados) son **tras recalibrar**; entre paréntesis,
  antes de recalibrar.

| Modelo | Variables | AUC OOF (sd folds) | Estabilidad OOF | AUC OOT | Gini medio OOT | **Estabilidad OOT** | ECE OOT | O/E OOT | Private LB | Notas |
|---|---|---|---|---|---|---|---|---|---|---|
| Scorecard WoE + logística | 186 → 25 | 0,766 (0,013) | 0,508 | 0,798 | 0,586 | **0,568** | 0,0044 (0,0092) | 0,84 (0,70) | — | WoE monótona, \|ρ\| ≤ 0,7, VIF < 5, los 25 coeficientes con el signo esperado |
| LightGBM monotónico | | | | | | | | | — | Champion candidato |
| LightGBM + calibración | | | | | | | | | — | |
| Ensemble | | | | | | | | | — | |

> **OOT > OOF no indica mejor generalización.** El periodo post-COVID es más fácil de
> discriminar:
> - El Gini medio de los folds baja de 0,55 a 0,50 en las ventanas pre-COVID (27–66) y sube a
>   0,57 en la primera ventana post-COVID (67–76).
> - Un modelo pre-COVID tiene Gini 0,34 dentro de su propia muestra y 0,39 en el OOT
>   (`02_temporal_drift` §c).
>
> La comparación justa entre modelos es en el mismo OOT, no frente a su OOF.
>
> **Calibración:** en el OOT el impago sigue bajando respecto a 69–76. Tras recalibrar, la PD
> aún sobreestima un 16 % (O/E 0,84, frente a 1,00 en la ventana de calibración). Hay que
> monitorizarla y recalibrar periódicamente (semana 5).

Detalle por fold, Gini semanal del OOT, coeficientes y traza de la selección:
`reports/metrics/<modelo>_strict.json` y MLflow
(`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

> Rellena esta tabla a medida que avances. Incluye siempre la **puntuación en el leaderboard privado**
> (envío tardío) para dar una referencia objetiva.

## 8. Plan de trabajo (6 semanas)

| Semana | Entregable |
|---|---|
| 1 | Descarga, EDA (`01_eda.ipynb`), agregación de tablas depth 1/2, split temporal |
| 2 | Baseline scorecard (WoE/IV) + métrica oficial + tests |
| 3 | LightGBM con restricciones de monotonía, tuning con validación temporal, MLflow |
| 4 | Calibración, conversión PD→score, reason codes SHAP, análisis de fairness |
| 5 | Monitorización PSI/CSI, simulación champion/challenger, envío tardío a Kaggle |
| 6 | API + Docker, model card, informe de validación, pulido del README |

## 9. Documentación

- [Model card](docs/model_card.md)
- [Informe de validación](docs/validation_report.md)
- [Registro de decisiones](docs/decisions.md)

## 10. Licencia y datos

Código bajo licencia MIT. Los datos pertenecen a Home Credit y se rigen por las
[reglas de la competición](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules);
no se redistribuyen en este repositorio.
