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
make train MODEL=scorecard    # o MODEL=lgbm_champion / lgbm_tuned; métricas en MLflow (sqlite:///mlflow.db) y reports/metrics/
make tune                     # Optuna ≤ 50 trials en los folds temporales → configs/model_lgbm_tuned.yaml
make ablate                   # ablación pre-registrada (ADR-005) → reports/metrics/ablation_*.json
make evaluate                 # informe semanal del champion → reports/monitoring/ (RUN=<run>)
make drift                    # solo drift (PSI del score, CSI top-20), sin etiqueta
make register                 # MLflow: champion y challengers con alias (configs/registry.yaml)
make kaggle                   # dataset privado + notebook de envío en kaggle/build/ (no sube)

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
| Scorecard WoE + logística | 186 → 25 | 0,762 (0,018) | 0,496 | 0,797 | 0,584 | **0,564** | 0,0051 (0,0100) | 0,82 (0,68) | — | WoE monótona, \|ρ\| ≤ 0,7, VIF < 5, los 25 coeficientes con el signo esperado |
| LightGBM tuneado (challenger) | 236 | 0,823 (0,009) | 0,622 | 0,850 | 0,691 | 0,673 | 0,0034 (0,0097) | 0,86 (0,69) | — | Con las 21 sospechosas de desfase: riesgo de modelo material (ADR-008) |
| **LightGBM champion** | 209 | 0,819 (0,008) | 0,614 | 0,845 | 0,683 | **0,666** | 0,0029 (0,0092) | 0,88 (0,70) | — | `configs/model_lgbm_champion.yaml`; 114 restricciones (método `basic`, verificadas en las predicciones) de monotonía derivadas de la WoE; sin sospechosas ni `*_4187*` (ablación de ADR-005) |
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
- **Equidad al corte de negocio:**
  - **Edad:** AIR 0,73 en < 25, justificado por el riesgo (impago del 6,1 %, O/E 1,47).
  - **Sexo:** no es variable. Misma aprobación (AIR 0,996), pero el O/E es 0,72 en mujeres y
    1,18 en hombres.
  - **Tipo de ingresos:** sin alertas.
- **Quitar la edad** cuesta 0,021 de estabilidad OOT y empeora la calibración de los jóvenes.
  Se mantiene, y el modelo sin edad queda como challenger pendiente de cumplimiento normativo.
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

- **Issue abierta: hueco con el leaderboard.** Candidatos, sin medir:
  - el modelo final solo ve las semanas 10–66; no se ha reentrenado con 10–91 para el envío;
  - qué variables salen del perfil de nulos en el test oculto. Kaggle no muestra el log del
    reentreno; localizarlas exige más envíos de sondeo (búsqueda binaria por grupos);
  - la penalización por pendiente en un test más largo.

## 9. Plan de trabajo (6 semanas)

| Semana | Entregable |
|---|---|
| 1 | Descarga, EDA (`01_eda.ipynb`), agregación de tablas depth 1/2, split temporal |
| 2 | Baseline scorecard (WoE/IV) + métrica oficial + tests |
| 3 | LightGBM con restricciones de monotonía, tuning con validación temporal, MLflow |
| 4 | Calibración, conversión PD→score, reason codes SHAP, análisis de fairness. **Incluye la ablación de la edad** (`person_1_birth_259D_days_max`, la variable con más peso de la scorecard): coste en Gini y estabilidad de quitarla, para decidir con números si se usa |
| 5 | Monitorización PSI/CSI, simulación champion/challenger, envío tardío a Kaggle. **Challenger de recalibración en ventana móvil:** recalibrar con las últimas semanas frente al calibrador fijo de 69–76, cuyo O/E en el OOT es 0,88 |
| 6 | API + Docker, model card, informe de validación, pulido del README |

## 10. Documentación

- [Model card](docs/model_card.md)
- [Informe de validación](docs/validation_report.md)
- [Registro de decisiones](docs/decisions.md)

## 11. Licencia y datos

Código bajo licencia MIT. Los datos pertenecen a Home Credit y se rigen por las
[reglas de la competición](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/rules);
no se redistribuyen en este repositorio.
