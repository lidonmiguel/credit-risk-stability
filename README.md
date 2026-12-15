# Credit Risk Model Stability — Governed Scoring Platform

> Plataforma de *credit scoring* de extremo a extremo sobre la competición
> [Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability)
> de Kaggle. El objetivo no es solo maximizar el Gini, sino entregar un modelo **estable en el
> tiempo, calibrado, explicable y monitorizable**, como exigiría un banco en producción.

[![CI](https://github.com/lidonmiguel/credit-risk-stability/actions/workflows/ci.yml/badge.svg)](https://github.com/lidonmiguel/credit-risk-stability/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2) ![Docker](https://img.shields.io/badge/API-FastAPI_%2B_Docker-009688) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**TL;DR (English).** A bank-grade probability-of-default model for thin-file consumer lending,
built on Home Credit's Kaggle data, where the target is a Gini that stays stable week after week
through the COVID shock. On 15 out-of-time weeks the monotone LightGBM champion reaches a mean
weekly Gini of **0.683** (stability metric **0.666**) vs. **0.584** for a WoE scorecard, and
approves 78.6 % of applicants at a **0.73 %** default rate. What sets it apart is governance over
leaderboard: strict anti-leakage on event dates, a +0.007 challenger rejected for leakage risk,
verified monotonicity, reason codes, fairness review, MLflow registry, a FastAPI/Docker service
and an independent validation report. The rest of this README is in Spanish.

---

## Resumen ejecutivo

**Qué es.** Un modelo de probabilidad de impago (PD) para crédito al consumo a clientes con
poco historial, con todo lo que lo rodea en un banco:
- reglas anti-fuga;
- selección por estabilidad;
- calibración;
- reason codes para la carta de denegación;
- equidad;
- estrategia de decisión;
- monitorización semanal;
- registro con regla de promoción;
- una API desplegable;
- un informe de validación independiente.

**Resultado** (fuera de tiempo, semanas 77–91, nunca usadas para decidir nada):

| | Champion LightGBM monotónico | Scorecard WoE (benchmark) |
|---|---|---|
| Gini semanal medio | **0,683**, pendiente +0,003 | 0,584 |
| Métrica oficial de estabilidad | **0,666** | 0,564 |
| Aprobación / impago de los aprobados (política 80/10) | 78,6 % / **0,73 %** | 76,9 % / 0,93 % |
| Swap-set a igual aprobación | entran 9.291 al 1,5 % de impago; salen 9.291 al 5,1 % | — |
| Leaderboard privado de Kaggle | **0,403** (techo honesto ≈ 0,53, sin *metric hacking*) | — |

**Decisiones que lo diferencian de un notebook de Kaggle:**
- **Gobierno antes que métrica.** Hay un challenger que gana +0,007 y no se promueve: usa 21
  variables sospechosas de desfase. La política de fechas de Kaggle da +0,020 en el
  leaderboard y tampoco se usa: es información que no existiría en la fecha de decisión.
- **Pruebas antes de creer:**
  - un detector de fuga que no superó sus controles no se usa para decidir;
  - un bug de LightGBM que rompía la monotonía se reprodujo y se aisló;
  - las restricciones se verifican sobre las predicciones.
- **Nada se puntúa en silencio.** La API y el notebook de Kaggle fallan si la entrada se sale
  del contrato de tipos o del perfil de nulos. Ese control detectó que el test oculto de Kaggle
  es distinto (ADR-011).
- **La carta de denegación lleva exactamente los motivos del registro interno**, con
  redacción neutra. Un test lo garantiza.

**Veredicto de validación: apto con condiciones** ([informe](docs/validation_report.md)):
- **Calibración:** sobreestima el riesgo en el periodo reciente (O/E 0,88; 0,53 en el mejor
  grado). Hace falta recalibrar por evento antes de usar la PD en pricing.
- **Edad:** el uso de la edad está pendiente de cumplimiento normativo.
- **Brecha con Kaggle:** el hueco con el leaderboard queda como issue abierta.

**Cómo verlo funcionar** (sin datos de Kaggle):

```bash
pip install -e ".[dev,gbdt,serving,tracking]"
python -m credit_risk.serving.demo --out demo                              # modelo sintético por el pipeline real
SERVING_DIR=demo/serving_model uvicorn credit_risk.serving.api:app        # http://localhost:8000/docs
python scripts/smoke_api.py --url http://localhost:8000 --request demo/request.json
```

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
 raw parquet (depth 0/1/2) ── contrato artifacts/schema.json (tipos estrictos)
        │
        ▼
 data/ (load, leakage: política strict, records, aggregate en 2 niveles) ── por lotes de case_id
        │
        ▼
 features/ (estabilidad R0–R7, WoE monótona, restricciones de monotonía) ── artifacts/features_*.json
        │
        ├──► models/scorecard.py (WoE + logística)      ┐
        └──► models/gbdt.py (LightGBM monotónico)       ┴─► models/calibration.py (Platt en 69–76)
                                                                    │
        ┌───────────────────────────┬───────────────────────────────┼────────────────────────┐
        ▼                           ▼                               ▼                        ▼
 evaluation/ (métrica oficial,  explain/ (SHAP → reason   monitoring/ (PSI/CSI, O/E    MLflow registry
 fairness, estrategia)          codes, carta = registro)  por grupo, recalibración,   (alias champion /
                                                          control de entrada)         challengers)
                                                                                            │
                                         export-serving (modelo del alias + contrato) ◄─────┘
                                                            │
                          ┌─────────────────────────────────┴──────────────────────────┐
                          ▼                                                            ▼
             serving/api.py: FastAPI en Docker                       kaggle/: notebook sin internet
             (registros crudos → mismo pipeline → PD,                (modelo portable + mismo pipeline)
              score, decisión, reason codes)
```

## 5. Estructura del repositorio

```
credit-risk-stability/
├── artifacts/               # contrato de esquema y listas de variables (versionados)
├── configs/                 # datos, políticas, modelos, ablación, registro
├── data/                    # raw / processed (ignorados por git: no se suben datos)
├── docs/                    # model card, informe de validación, decisiones (ADR-001…011)
├── notebooks/               # EDA, deriva, explicabilidad, equidad, estrategia (con salidas)
├── reports/                 # métricas por run, monitorización, validación
├── kaggle/                  # notebook de envío (sin internet)
├── scripts/                 # reproducción, validación, Kaggle, smoke test de la API
├── src/credit_risk/
│   ├── data/                # carga con contrato, política anti-fuga, agregación
│   ├── features/            # selección por estabilidad, WoE, monotonía
│   ├── models/              # scorecard, LightGBM, calibración, tuning, ablación, registro
│   ├── evaluation/          # métrica oficial, calibración, equidad, estrategia
│   ├── explain/             # SHAP, reason codes, textos de las variables
│   ├── monitoring/          # informe semanal, recalibración, control de entrada
│   └── serving/             # paquete de servicio, API, modelo de demostración
├── tests/                   # pytest: métricas, pipeline, modelos, monitorización y API
├── docker/                  # imagen de la API
└── .github/workflows/       # CI: lint, tests (py3.11/3.12) e integración Docker por HTTP
```

## 6. Quickstart

```bash
# 1. Entorno
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,gbdt,serving,tracking,explain,viz]"

# 2. Datos (requiere credenciales de Kaggle; nunca se suben al repo)
credit-risk download

# 3. Reproducción desde cero: datos crudos → todos los resultados, y comparación con git
python scripts/reproduce.py            # --with-tune / --with-ablation; ver Reproducción

# 4. API con el champion del registro
credit-risk export-serving --alias champion --out serving_model
docker build -f docker/Dockerfile -t credit-risk-api .
docker run -p 8000:8000 -v "$PWD/serving_model:/srv/model:ro" credit-risk-api
```

Pasos sueltos (`Makefile`): `features`, `eda`, `stability`, `select`, `train MODEL=…`, `tune`,
`ablate`, `evaluate RUN=…`, `drift`, `register`, `kaggle`, `export-serving`, `demo`, `serve`,
`docker-build`, `docker-run`, `smoke`. Pruebas cuantitativas de validación:
`python scripts/validation_tests.py`.

### Reproducción

`scripts/reproduce.py` regenera todo desde los datos crudos: variables, notebooks, selección,
entrenamientos, monitorización, registro, validación y paquete de la API. Después compara el
resultado con lo versionado en git. Se ejecutó en un clon limpio (116 min, con ablación).
**Coincide dentro de una tolerancia, no bit a bit:**

| Qué se compara | Tolerancia | Observado |
|---|---|---|
| Listas de variables | ≤ 1 variable por lista | 1: `credit_bureau_a_1_credlmt_935A_min`, en el umbral de R5 (\|ρ\| ≈ 0,90 con `residualamount_856A_min`) |
| Estabilidad OOT de cada run | ± 0,001 | champion reentrenado con las listas versionadas: Δ 0,0008 |
| Resto de métricas OOF/OOT | se muestran, no deciden | con la lista cambiada: máx \|Δ\| 0,005 en el champion, 0,014 en una ablación |

Las tablas de estabilidad salen idénticas. La causa de la diferencia es el **orden de filas**,
no los datos:

- **Polars en modo streaming** no garantiza el orden. La submuestra posicional del filtro de
  redundancia (`gather_every`) cambia entre ejecuciones, y una correlación en el umbral cambia
  de lado.
- **LightGBM**, con submuestreo de filas y columnas, depende del orden de filas del dataset
  de entrenamiento.

Ninguna diferencia cambia las conclusiones: son un orden de magnitud menores que la
variabilidad entre folds (desviación del AUC 0,008). Hacerlo determinista está en
[Trabajo futuro](#8-trabajo-futuro).

### API

`POST /score` recibe los **registros crudos** de la solicitud, por tabla y con los nombres del
contrato. Las variables se calculan en el servidor con el mismo código que en entrenamiento,
así que no hay *training/serving skew*. Un test comprueba que son idénticas a las del dataset
de entrenamiento. Ejemplo con el modelo sintético de demostración:

```json
{"case_id": 0, "date_decision": "2020-07-09",
 "tables": {"static_0":  [{"annuity_780A": 5014.6, "credamount_770A": 150438.5}],
            "person_1":  [{"num_group1": 0, "birth_259D": "1967-04-04", "mainoccupationinc_384A": 32085.6}]}}
```

```json
{"case_id": 0, "pd": 0.0087, "score": 623.9, "decision": "aprobar",
 "reasons": [{"rank": 1, "feature": "credamount_770A", "text": "…", "shap": 0.0005}],
 "model": {"name": "credit-risk-pd", "alias": "champion", "version": "1", "run_name": "…", "run_id": "…"},
 "cutoffs": {"approve_max_pd": 0.0878, "decline_min_pd": 0.1728}, "timings_ms": {"features": 497, "model": 45}}
```

- **Errores explícitos:**
  - `422 contract`: tabla o columna desconocida, tipo no convertible o `case_id`
    incoherente, con la ruta de cada error;
  - `422 input_out_of_profile`: falta un dato que en desarrollo nunca falta;
  - `503`: no hay modelo cargado.
- **Otros endpoints:** `GET /health` (versión del registro) y `GET /contract` (tablas,
  variables obligatorias y cortes).
- **Modelo real:** con el champion, un caso del test público da la misma PD, al bit, que el
  notebook de Kaggle, en 0,6–0,8 s.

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
| Scorecard WoE + logística | 186 → 25 | 0,762 (0,018) | 0,496 | 0,797 | 0,584 | **0,564** | 0,0051 (0,0100) | 0,82 (0,68) | — | WoE monótona, \|ρ\| ≤ 0,7, VIF < 5, los 25 coeficientes con el signo esperado |
| LightGBM tuneado (challenger) | 236 | 0,823 (0,009) | 0,622 | 0,850 | 0,691 | 0,673 | 0,0034 (0,0097) | 0,86 (0,69) | 0,408 | Con las 21 sospechosas de desfase: riesgo de modelo material (ADR-008) |
| **LightGBM champion** | 209 | 0,819 (0,008) | 0,614 | 0,845 | 0,683 | **0,666** | 0,0029 (0,0092) | 0,88 (0,70) | **0,403** | `configs/model_lgbm_champion.yaml`; 114 restricciones (método `basic`, verificadas en las predicciones) de monotonía derivadas de la WoE; sin sospechosas ni `*_4187*` (ablación de ADR-005) |

> **OOT > OOF no indica mejor generalización.** El periodo post-COVID es más fácil de
> discriminar:
> - El Gini medio de los folds baja de 0,55 a 0,50 en las ventanas pre-COVID (27–66) y sube a
>   0,57 en la primera ventana post-COVID (67–76).
> - Un modelo pre-COVID tiene Gini 0,34 dentro de su propia muestra y 0,39 en el OOT
>   (`02_temporal_drift` §c).
>
> La comparación justa entre modelos es en el mismo OOT, no frente a su OOF.

![Solicitudes y tasa de impago por semana](reports/figures/weekly_default.png)

*El efecto COVID: las solicitudes caen a 825 en abril de 2020 y la tasa de impago pasa de
picos del 5 % a estabilizarse en torno al 2,2 %, de modo que el OOT (sombreado) vive en un
régimen distinto del de la mayor parte del desarrollo.*

>
> **El OOT no ejercita la penalización por pendiente.** La métrica oficial resta 88 · min(0,
> pendiente), pero en el OOT las pendientes de todos los modelos son positivas (de +0,002 a
> +0,004) porque el Gini sube en el periodo post-COVID. La penalización vale 0 y la
> estabilidad OOT se reduce a Gini medio − 0,5 · dispersión de los residuos. No dice nada de
> cómo se degradaría cada modelo si el Gini cayera; para eso están las pendientes de los folds
> pre-COVID y la monitorización (semana 5).
>
> **Las restricciones de gobierno mejoraron la estabilidad OOT, no solo la explicabilidad:**
> 0,532 sin restricciones frente a 0,564 con WoE monótona, filtros de correlación/VIF y
> stepwise con signos (ADR-007, con el binning unificado de WoE y PSI; con deciles era
> 0,496 → 0,568). Sin restricciones, la selección por IV llenaba la scorecard
> con variantes de la misma señal (máximos, medias y ventanas de días de mora, DPD), que
> derivan juntas cuando cambia el comportamiento de pago. Con |ρ| ≤ 0,7 y VIF < 5 entran
> familias distintas (edad, antigüedad laboral, prórrogas, solicitudes previas, buró), cuyos
> errores no están correlacionados. Por eso el Gini semanal fluctúa menos y cae menos.
>
> **LightGBM (ADR-008):**
> - **El tuning no compensa su coste:** +0,0004 de estabilidad OOT tras 6,6 h de cómputo (50
>   trials de Optuna, 19 completos), dentro del ruido. La estabilidad la deciden las variables
>   y las restricciones, no los hiperparámetros. Con este presupuesto, el siguiente esfuerzo va
>   a los datos, no a la búsqueda.
> - **Ablación pre-registrada:** quitar las 21 sospechosas de desfase cuesta 0,008 de
>   estabilidad, por encima del umbral de 0,005. Por regla, el champion va sin ellas y el
>   modelo con ellas queda como challenger documentado.
> - **Resto de bloques:**
>   - `firstquarter_103L` sola, coste −0,0001;
>   - `*_4187*` frente a 10 semanas más de historia, +0,0001;
>   - `tax_registry_*`, ya fuera por las reglas de selección.
>
> - **Bloque 4, `strict` frente a `competition`** (champion sin re-tuning, misma lista de 209
>   variables; solo cambian los valores):
>
>   | | `strict` | `competition` | Δ |
>   |---|---|---|---|
>   | AUC OOT | 0,8454 | 0,8464 | +0,0010 |
>   | Gini medio OOT | 0,6826 | 0,6855 | +0,0029 |
>   | Estabilidad OOT | 0,6660 | 0,6690 | +0,0030 |
>   | Estabilidad OOF | 0,6144 | 0,6151 | +0,0007 |
>
>   La política de fechas de la competición vale +0,003 en el OOT y +0,001 en los folds, del
>   orden del ruido entre folds. El champion se queda en `strict` (ADR-008).
>
> **Calibración:** en el OOT el impago sigue bajando respecto a 69–76. Tras recalibrar, la PD
> aún sobreestima el impago: O/E 0,82 en la scorecard y 0,88 en el champion, frente a 1,00 en
> la ventana de calibración. Hay que monitorizarla y recalibrar periódicamente (semana 5).

**Explicabilidad, equidad y estrategia (semana 4, ADR-009; notebooks 05–07):**
- **Monotonía verificada sobre las predicciones:** 0 violaciones en las 114 restricciones con
  el método `basic`. `advanced`, el de la semana 3, violaba 102 por un bug conocido de
  LightGBM con NaN en el entrenamiento (PR #7565; `scripts/repro_lgbm_monotone.py`).
- **Reason codes:** top 4 de contribuciones SHAP positivas, con las descripciones de
  `feature_definitions.csv`. El 100 % de las denegaciones tiene 4 motivos.

  ![Top-20 variables del champion por media de |SHAP|](reports/figures/shap_top20_champion.png)

  *Importancia global del champion: la anualidad y el historial de buró (número de contratos,
  meses desde el último impago) dominan; la edad es la 4.ª variable, lo que motiva la revisión
  de equidad.*
- **Equidad al corte de negocio:**
  - **Edad:** AIR 0,73 en < 25, justificado por el riesgo (impago del 6,1 %, O/E 1,47).
  - **Sexo:** no es variable. Misma aprobación (AIR 0,996), pero el O/E es 0,72 en mujeres y
    1,18 en hombres.
  - **Tipo de ingresos:** sin alertas.
- **Quitar la edad** cuesta 0,021 de estabilidad OOT y empeora la calibración de los jóvenes.
  Se mantiene, y el modelo sin edad queda como challenger pendiente de cumplimiento normativo.

  ![Tasa de aprobación por edad, champion frente a modelo sin edad](reports/figures/fairness_age_ablation.png)

  *Sin la edad, la aprobación de los menores de 25 sube del 64 % al 72 % (AIR 0,73 → 0,84),
  a cambio de 0,021 de estabilidad y peor calibración en ese grupo.*
- **Reason codes de la carta:** son los mismos que los del registro interno, con redacción
  neutra; no se ocultan motivos.
- **Política 80 % aprobar / 10 % revisar:**
  - champion: aprueba el 78,6 % del OOT con un impago del 0,73 %;
  - scorecard: aprueba el 76,9 % con un impago del 0,93 %.
- **Swap-set a igual aprobación:** las solicitudes que entran impagan un 1,5 % y las que
  salen, un 5,1 %.

**Monitorización y registro (semana 5, ADR-010):**
- **Informe semanal del champion** (`make evaluate`; `reports/monitoring/summary_lgbm_champion_strict.md`):
  - sin drift de población (PSI del score ≤ 0,02) y Gini estable;
  - la calibración global se degrada: O/E en WARNING o ALERT en 7 de 15 semanas, porque el
    impago sigue cayendo.
- **Recalibración en ventana móvil (8 semanas):**
  - con la etiqueta inmediata, el O/E agregado pasa de 0,88 a 0,96;
  - con 4 semanas de retraso solo mejora 5 de 15 semanas: se queda el calibrador fijo, con
    recalibración por evento.
- **MLflow:** `credit-risk-pd` con los alias `champion`, `challenger_lag_suspects`,
  `challenger_no_age` y `challenger_scorecard`.
  - La regla de promoción aplica el gobierno antes que la métrica. El challenger con las
    sospechosas de desfase gana +0,007, pero está bloqueado.
- **Kaggle:** `make kaggle` prepara un dataset privado (paquete, polars y modelo portable) y
  el notebook `kaggle/submission.ipynb`; no sube nada. Resultados en la sección siguiente.

Detalle por fold, Gini semanal del OOT, coeficientes y traza de la selección:
`reports/metrics/<modelo>_strict.json` y MLflow
(`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

### Resultados en Kaggle

Envíos tardíos del 2026-12-14 (dataset y notebook privados, sin internet; ADR-011):

| Envío | Público | Privado | OOT interno |
|---|---|---|---|
| Champion `lgbm_champion_strict` | 0,48007 | **0,40303** | 0,6660 |
| Challenger `lgbm_tuned_strict` | 0,48256 | 0,40806 | 0,6734 |
| Referencia `lgbm_champion_competition` (mismos hiperparámetros, política de fechas `competition`) | 0,50128 | 0,42314 | 0,6690 |

- **Tiempo:** unos 6 minutos del envío a la puntuación, cola incluida. El test se procesa en
  8 lotes de `case_id`. Cota medida en local: 1,5 M casos en 88 s y 9,8 GB de RAM.
- **Techo honesto: ≈ 0,53 en privado.** Según el writeup del 1.er puesto, es el techo sin
  *metric hacking*; las medallas de oro (0,57–0,59) lo incluyen. **Este proyecto no usa
  *metric hacking*, a propósito:** manipular el score por semana para bajar la penalización
  de la métrica no sirve para decidir créditos.
- **Hueco a explicar: 0,13 (strict) y 0,11 (competition), no 0,26.** El OOT interno no
  ejercita la penalización por pendiente de la misma forma que un test más largo y posterior.
- **Lo que está medido:**
  - **Política de fechas: +0,020 en privado.** En el OOT valía +0,003, así que en el test
    oculto pesa unas 7 veces más. Sigue sin ser champion: usa información que puede no
    existir en la fecha de decisión (ADR-005).
  - **El test oculto se sale del perfil de entrada.** Con el control fail-loud de nulos
    (`monitoring.input_checks`), el notebook falla en el test oculto con el modelo `strict` y
    también con el `competition`. Al menos una variable llega con una proporción de nulos
    fuera de lo visto en las semanas 10–91, y no la provoca la política de fechas. El mismo
    control no salta en ningún bloque de semanas 10–91 y sí en 0–9, el régimen de cobertura
    que ya se excluye del entrenamiento.
- **Lo que no está explicado** (≈ 0,09–0,11): pasa a [Trabajo futuro](#8-trabajo-futuro) como
  issue abierta.

## 8. Trabajo futuro

Por prioridad (las condiciones de la validación, primero):

1. **Issue abierta: hueco con el leaderboard** (≈ 0,09–0,11 sin explicar; ADR-011).
   Candidatos, sin medir:
   - el modelo final solo ve las semanas 10–66;
   - qué variables salen del perfil de nulos en el test oculto. Kaggle no muestra el log del
     reentreno: localizarlas exige más envíos de sondeo, con búsqueda binaria por grupos de
     variables;
   - la penalización por pendiente en un test más largo.
2. **Reentreno con todo el histórico etiquetado** (10–91) y calibrador en la ventana más
   reciente, antes de cualquier despliegue (F-05).
3. **Recalibración por evento en producción** (condición C1): automatizar el disparo (4
   semanas seguidas con el O/E global fuera de rango), con firma de validación.
4. **Indicadores tempranos de impago** (mora a 30/60 días): la etiqueta a 90 días llega con
   meses de retraso y hoy solo PSI/CSI y el control de entrada son inmediatos.
5. **Cumplimiento normativo:**
   - decidir sobre la edad (challenger sin edad registrado);
   - valorar una calibración por segmento para la brecha por sexo, que no es variable del
     modelo.
6. **LightGBM:** volver a `advanced` cuando se publique el fix de la monotonía con NaN (PR
   #7565). El test `test_monotone_method_is_not_advanced` obliga a revisar la decisión.
7. **Ensemble scorecard + GBDT:** no se ha probado. La scorecard aporta errores poco
   correlacionados y es el benchmark regulatorio.
8. **API en producción:**
   - autenticación y registro persistente de cada decisión con sus motivos;
   - endpoint por lotes sobre el pipeline batch;
   - latencia: las variables se reconstruyen en ~0,5 s por solicitud; se podría
     precalcular la parte de buró.
9. **Reproducción bit a bit:**
   - orden determinista por `case_id` al escribir y cargar el dataset de variables, y
     submuestra de R5 por `case_id`, no por posición;
   - LightGBM determinista (`deterministic=True`, `force_row_wise`/`force_col_wise`; `n_jobs`
     ya está fijo en 8);
   - test que baraje las filas y exija el mismo resultado; después, regenerar la cadena y
     bajar la tolerancia de `reproduce.py` a 1e-6.

## 9. Plan de trabajo (6 semanas)

| Semana | Entregable | Estado |
|---|---|---|
| 1 | Descarga, EDA, contrato de esquema, política anti-fuga, agregación de tablas depth 1/2, split temporal | ✅ |
| 2 | Scorecard WoE/IV, métrica oficial, selección por estabilidad (R0–R7) | ✅ |
| 3 | LightGBM monotónico, tuning por estabilidad, ablación pre-registrada, MLflow | ✅ |
| 4 | Calibración, PD → score, reason codes, monotonía verificada, equidad (con la ablación de la edad), estrategia | ✅ |
| 5 | Monitorización semanal, recalibración en ventana móvil, registro con regla de promoción, envío a Kaggle | ✅ |
| 6 | API + Docker con prueba de integración en CI, control de entrada, informe de validación, reproducción desde cero | ✅ |

## 10. Documentación

- [Model card](docs/model_card.md)
- [Informe de validación](docs/validation_report.md)
- [Registro de decisiones](docs/decisions.md)

## 11. Licencia y datos

Código bajo licencia [MIT](LICENSE). Los datos pertenecen a Home Credit y se rigen por las
[reglas de la competición](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules);
no se redistribuyen en este repositorio.
