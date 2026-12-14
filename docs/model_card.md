# Model Card — Credit Risk PD Model

> Formato inspirado en *Model Cards for Model Reporting* (Mitchell et al., 2019) y en la
> documentación habitual de validación de modelos de riesgo. Secciones 1–6 al cierre de la
> semana 4 (2026-12-13); 7–10, en las semanas 5–6 (2026-12-14).

## 1. Detalles del modelo
- **Nombre / versión:** `credit-risk-pd`, run `lgbm_champion_strict`
  (`configs/model_lgbm_champion.yaml`; métricas en `reports/metrics/lgbm_champion_strict.json`,
  run de MLflow con el mismo nombre). El bundle (`models/lgbm_champion_strict/model.joblib`)
  guarda modelo, calibrador, lista de variables y su SHA-256.
- **Tipo:** LightGBM binario (477 árboles, 142 hojas, `learning_rate` 0,05) con 114
  restricciones de monotonía derivadas de la WoE (método `basic`, ADR-009) y
  calibración Platt (sigmoide) sobre el margen.
- **Variables:** 209, todas en modo `strict` (solo información conocida en `date_decision`).
  Excluidas por la ablación de ADR-008: las 21 sospechosas de desfase de extracción y el
  bloque `*_4187*`. Excluidos por diseño (regla R0): sexo y género.
- **Entrenamiento:** semanas 10–66 (1,14 M de casos); embargo 67–68; calibrador en 69–76
  ajustado con los scores del propio modelo final (ADR-007).
- **Challengers documentados:**
  - Scorecard WoE + logística (25 variables): referencia interpretable.
  - LightGBM con las 236 variables: riesgo de modelo material por las sospechosas (ADR-008).
  - Champion sin edad (`lgbm_champion_no_age_strict`), **pendiente de cumplimiento
    normativo** (ADR-009). Pasa a champion si cumplimiento no valida el uso de la edad.
    Coste medido: −0,021 de estabilidad OOT.
- **Fecha de entrenamiento:** 2026-12-13.
- **Responsable:** Miguel Lidón (proyecto de portfolio, sin uso productivo).

## 2. Uso previsto
- **Uso:** estimar la probabilidad de impago (PD) de solicitudes de crédito al consumo y
  convertirla en score (600 puntos = odds 50:1, 20 puntos dobla las odds) para la decisión de
  concesión.
- **Política de decisión de referencia** (`strategy` en `configs/base.yaml`, ADR-009):
  - **Aprobar** el 80 % de menor PD.
  - **Revisión manual** para el 10 % siguiente.
  - **Denegar** el resto.

  Los cortes se fijan en la ventana de calibración (69–76) y se aplican al OOT sin
  reajustar.

  **El 80/10 es un supuesto de negocio documentado, no un óptimo.** Una política real lo
  fijaría por rentabilidad (pérdida esperada frente a margen por crédito) y por la capacidad
  del equipo de revisión. Los resultados de §6 y de la estrategia (notebook 07) dependen de
  este corte.
- **Usuarios:**
  - analistas de riesgos;
  - motor de decisión automática, con revisión humana en la banda intermedia;
  - gestores que comunican la denegación, con los reason codes (top 4).
- **Fuera de alcance:**
  - fijación de precios y de límites;
  - clientes empresa;
  - cálculo de capital (la PD no es *through-the-cycle* ni está ajustada a recesión);
  - cualquier uso de los atributos protegidos.

## 3. Datos
- **Fuente:** Home Credit – Credit Risk Model Stability (Kaggle). Variables anonimizadas;
  descripciones de `feature_definitions.csv`, con un par intercambiado corregido
  (`pmts_month_158T` ↔ `pmts_month_706T`).
- **Periodo de desarrollo:** semanas 0–76; el modelo usa la 10–76 (`train_from_week`,
  ADR-006). **Out-of-time:** semanas 77–91 (159.461 solicitudes).
- **Ventana de calibración:** semanas 69–76 (66.053 solicitudes, post-COVID).
- **Definición de impago:** `target = 1` según la competición.
- **Tasa de impago:**
  - 3,26 % en el desarrollo;
  - 2,33 % en la calibración;
  - 2,14 % en el OOT (cambio de prior post-COVID).
- **Tratamiento de nulos, outliers y fuga temporal:**
  - **Nulos:** son un tramo propio de la WoE en la scorecard y nulos nativos en LightGBM. El
    código de relleno `a55475b1` cuenta como nulo, y un caso sin registros en una fuente tiene
    sus agregadas nulas (ADR-007).
  - **Fuga temporal:** se aplica la política `strict`: cada registro se filtra por su fecha de
    evento frente a `date_decision` (ADR-005). El modo `competition` aporta +0,003 de
    estabilidad OOT (ADR-008) y no se usa.
  - **Outliers:** no se tratan aparte. LightGBM y los tramos por cuantiles de la WoE son
    invariantes a la escala de las colas.

## 4. Métricas
Champion `lgbm_champion_strict`. La métrica oficial (`gini_stability`) y el AUC/KS se calculan
sobre el margen; ECE y Brier, sobre la PD recalibrada (entre paréntesis, antes de recalibrar).

| Conjunto | Casos | AUC | Gini (AUC) | Gini medio semanal | Gini estabilidad | KS | ECE | O/E | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Desarrollo (OOF, folds 27–76) | 50 semanas | 0,817 (folds 0,819 ± 0,008) | 0,633 | 0,631 | 0,614 | 0,483 | — | — | — |
| Calibración (69–76) | 66.053 | 0,833 | 0,667 | — | — | 0,513 | 0,0010 (0,0060) | 1,00 (0,80) | 0,0211 |
| Out-of-time (77–91) | 159.461 | **0,845** | 0,691 | 0,683 | **0,666** | 0,538 | 0,0029 (0,0092) | 0,88 (0,70) | 0,0195 |
| Kaggle (test oculto, posterior) | — | — | — | — | **0,403** privado / 0,480 público | — | — | — | — |

- **Componentes de la estabilidad OOT:** Gini medio 0,683, pendiente +0,0028 (no penaliza),
  dispersión de residuos 0,033. La comparación justa con otros modelos es en el mismo OOT
  (README §7): scorecard 0,564; challenger con las sospechosas de desfase 0,673.
- **OOT > OOF no indica mejor generalización:** el periodo post-COVID es más fácil de
  discriminar (ADR-007).
- **Gráficos:**
  - Gini semanal del OOT: `reports/metrics/lgbm_champion_strict.json` (`weekly_gini_oot`).
  - Distribución de score y tasas de impago por banda: notebook 07 y
    `reports/strategy_bands_champion.csv`.

## 5. Explicabilidad
Notebook 05 (`reports/notebooks/05_explainability.html`), ADR-009.

- **SHAP global** (TreeSHAP exacto, log-odds sin calibrar, 30.000 solicitudes del OOT; top 20
  en `reports/shap_top20_champion.csv`). Las 10 primeras, con su restricción:

  | # | Variable | Descripción | Restricción |
  |---|---|---|---|
  | 1 | `annuity_780A` | Cuota mensual | +1 |
  | 2 | `credit_bureau_a_1_numberofcontrsvalue_358L_max` | Nº de contratos cerrados (buró) | −1 |
  | 3 | `credit_bureau_a_1_dpdmaxdateyear_596T_months_mean` | Antigüedad del peor impago (buró) | −1 |
  | 4 | `person_1_birth_259D_days_max` | Edad | −1 |
  | 5 | `mobilephncnt_593L` | Personas con el mismo móvil | +1 |
  | 6 | `credit_bureau_a_1_numberofoverdueinstlmax_1039L_mean` | Cuotas vencidas en contratos activos (buró) | +1 |
  | 7 | `avgdpdtolclosure24_3658938P` | Mora media en los últimos 24 meses | +1 |
  | 8 | `person_1_empl_employedfrom_271D_days_max` | Antigüedad laboral | −1 |
  | 9 | `credit_bureau_a_2_active_pmts_dpd_1073P_pos_share_mean` | Cuota de pagos con mora (buró, contratos activos) | +1 |
  | 10 | `numinstunpaidmax_3546851L` | Máximo de cuotas impagadas | +1 |

- **Reason codes:** las 4 mayores contribuciones SHAP **positivas** (que aumentan el riesgo) de
  cada solicitud, traducidas con `feature_definitions.csv` y la agregación de cada variable.
  - **Cobertura:** el 100 % de las denegaciones tiene 4 motivos.
  - **Primer motivo más frecuente:** la cuota (26 %) y la mora media a 24 meses (25 %).
  - **Ejemplos:** el notebook 05 muestra 3 denegaciones: la más cercana al corte, la mediana
    y la de mayor PD.
  - **La edad es el primer motivo en el 2 % de las denegaciones.**
  - **Carta = registro interno:** la carta lleva los mismos motivos, en el mismo orden. Solo
    cambia la redacción, a un texto neutro (`explain.reason_wording`: «Edad del solicitante»).
    No hay mecanismo para ocultar motivos (test
    `test_letter_has_exactly_the_internal_reasons_including_age`). Un motivo que no se pueda
    mostrar se escala a cumplimiento como cuestión sobre la variable.
- **Monotonía verificada sobre las predicciones:**
  - método: curvas ICE en 25 cuantiles × 2.000 casos para cada una de las 114 restricciones;
  - resultado: 0 violaciones con `monotone_constraints_method: basic`;
  - figura PDP/ICE de las 6 principales: `reports/figures/pdp_ice_top6_champion.png`;
  - `advanced` e `intermediate` violaban restricciones (ADR-009).

## 6. Equidad
Notebook 06 (`reports/notebooks/06_fairness.html`), ADR-009. Corte de negocio: aprobar el 80 %
de menor PD de la ventana de calibración (78,6 % en el OOT). Grupos del titular (`person_1`).
El sexo nunca es variable del modelo (regla R0 y test `test_sex_is_never_a_feature`).

| Grupo | n | Impago real | Aprobación | AIR | Bad-approved | Good-rejected | O/E |
|---|---|---|---|---|---|---|---|
| < 25 | 6.698 | 6,1 % | 63,4 % | **0,73** | 26,9 % | 34,2 % | 1,47 |
| 25–34 | 30.283 | 3,0 % | 69,0 % | **0,80** | 20,4 % | 29,4 % | 0,88 |
| 35–44 | 34.667 | 2,2 % | 76,1 % | 0,88 | 22,7 % | 22,6 % | 0,84 |
| 45–54 | 27.561 | 1,8 % | 80,3 % | 0,93 | 28,8 % | 18,8 % | 0,80 |
| 55–64 | 33.444 | 1,4 % | 85,2 % | 0,98 | 33,6 % | 14,1 % | 0,79 |
| 65+ | 26.808 | 1,3 % | 86,7 % | 1,00 | 42,5 % | 12,7 % | 0,83 |
| Mujeres | 103.321 | 1,8 % | 78,5 % | 1,00 | 24,8 % | 20,5 % | 0,72 |
| Hombres | 56.140 | 2,8 % | 78,9 % | 1,00 | 29,4 % | 19,7 % | 1,18 |
| Tipo de ingresos (n ≥ 500) | — | 1,3–2,9 % | 74,5–85,6 % | ≥ 0,87 | — | — | 0,69–1,10 |

- **Edad:**
  - **AIR por debajo de 4/5 en < 25 y en el límite en 25–34.** Está justificado por el
    riesgo: su impago es 4,7 veces el de los mayores de 65 y el modelo incluso lo
    **subestima** (O/E 1,47).
  - **Ablación:** sin la edad, la estabilidad OOT cae 0,021 (cuatro veces el umbral de ADR-005)
    y el AIR de < 25 sube a 0,84. A cambio, su O/E empeora a 1,89 y el impago de sus
    aprobados pasa del 2,6 % al 3,0 %.
  - **Efecto de quitar la edad sobre los menores de 25:**
    - O/E de 1,47 a 1,89;
    - impago de los aprobados del 2,6 % al 3,0 %;
    - AIR de 0,73 a 0,84.
  - **Decisión:** el champion mantiene la edad y el modelo sin edad queda como challenger
    documentado, **pendiente de cumplimiento normativo**.
- **Sexo:** la aprobación es igual (AIR 0,996), pero la calibración no: el modelo
  sobreestima el riesgo de las mujeres (O/E 0,72) y subestima el de los hombres (1,18). No se
  corrige usando el sexo (prohibido); se monitoriza el O/E por sexo (semana 5).
- **Tipo de ingresos:** sin alertas. Las categorías `HANDICAPPED_*` (n ≈ 350) son demasiado
  pequeñas para concluir y solo se usan para medir.
- **Limitaciones:**
  - el análisis es en el OOT post-COVID;
  - los atributos son los del titular, no los de los co-solicitantes;
  - no hay *reject inference*: solo se observa el impago de los créditos concedidos en los
    datos de la competición.

## 7. Estabilidad y monitorización
Plan de ADR-010. Informe semanal en `reports/monitoring/` (`make drift`, `make evaluate`)
frente a la ventana de calibración (69–76). Cada señal se clasifica en OK, WARNING o ALERT.

| Señal | Latencia | WARNING / ALERT |
|---|---|---|
| PSI del score | inmediata | 0,10 / 0,25 |
| CSI de las 20 variables con más \|SHAP\| | inmediata | 0,10 / 0,25 |
| Gini semanal | impago observado | caída de 0,05 / 0,10 |
| O/E global | impago observado | \|O/E − 1\| ≥ 0,10 y \|z\| ≥ 2 / ≥ 0,20 y \|z\| ≥ 3 |
| O/E por sexo y por tramo de edad | impago observado | mismo criterio, sobre el **cambio** frente al nivel de referencia del grupo |
| Brecha O/E hombres / mujeres | impago observado | aumento frente a 1,6× con z ≥ 2 / ≥ 3 |

- **Niveles por grupo conocidos y documentados** (no alarman cada semana; se revisan
  trimestralmente):
  - mujeres O/E 0,72 y hombres 1,18;
  - menores de 25 O/E 1,47.
- **Resultado en el OOT** (77–91): 2 semanas OK, 11 WARNING y 2 ALERT.
  - Sin drift de población: PSI del score ≤ 0,02; CSI máximo de 0,11 en `days30_165L`.
  - El Gini es estable.
  - Lo que se degrada es la **calibración global**: el impago sigue cayendo y el O/E llega a
    0,74.
- **Recalibración:** calibrador fijo y **recalibración por evento**: con 4 semanas seguidas de
  O/E global no OK, Platt con las 8 últimas semanas maduras, previa validación.
  - La recalibración semanal en ventana móvil solo mejora con la etiqueta inmediata (O/E
    agregado 0,96). Con un retraso de 4 semanas mejora el O/E en 5 de 15 semanas, así que
    queda en sombra.
- **Reentrenamiento:** si hay ALERT de Gini 2 semanas seguidas o un CSI en ALERT en alguna de
  las 20 variables principales, o en la revisión anual.
- **Sustitución del champion:** solo con la regla de promoción de ADR-010:
  1. gobierno;
  2. evidencia (+0,005 de estabilidad);
  3. 4 semanas en sombra;
  4. firma de validación.

  El alias `previous_champion` permite revertir.

## 8. Limitaciones y riesgos
- Variables anonimizadas: interpretación de negocio limitada.
- Datos de un único proveedor y periodo; posible sesgo de selección (solo solicitudes aceptadas → *reject inference* no abordada).
- **Supuesto sobre Hacienda (ADR-005):** la fecha de respuesta del registro fiscal (siempre
  `date_decision` + 14 días) se trata como sello de extracción, no como el momento en que los datos
  están disponibles. `tax_registry_b_1` y `tax_registry_c_1` se filtran por su propia fecha de
  evento, pero `tax_registry_a_1` no tiene ninguna y se usa entera. Si en producción los datos de
  Hacienda llegan después de la decisión, el modelo usaría información no disponible. Mitigación:
  ablación con y sin `tax_registry_*` (semana 3) y confirmación con el propietario de los datos.
- **Política anti-fuga `strict`:** el modelo solo ve lo conocido en `date_decision`. El Gini
  publicado en Kaggle (modo `competition`, con la ventana de extracción de +14 días) no es
  comparable con el de este modelo.
- **Selección de variables (ADR-006/007):** estáticas y agregadas de las tablas depth 1/2 (186
  candidatas en la scorecard, de las que entran 25; 236 en el GBDT, de las que el champion usa
  209). El historial de contratos cerrados del buró (`a_2_closed`)
  y `credit_bureau_b_*` quedan fuera: aparecen a mitad del desarrollo (semanas 21 y 16) y no
  dejan 62 semanas de entrenamiento. Un caso sin registros en una fuente tiene todas sus
  agregadas nulas: no se distingue "sin historial" de "fuente no disponible".
- **Calibración en el OOT:** el calibrador se ajusta en las semanas 69–76 (ADR-007). En el OOT el
  impago sigue bajando, así que la PD recalibrada aún sobreestima un 12 % (O/E 0,88). Hay que
  monitorizar el O/E y recalibrar periódicamente.
- **Edad:** es la 4.ª variable del champion y está justificada por el riesgo (§6), pero su uso
  está pendiente de cumplimiento normativo. Si no se valida, la alternativa es el challenger
  sin edad: −0,021 de estabilidad OOT y peor calibración en los menores de 25 (O/E 1,89).
- **Calibración distinta por sexo:** el sexo no es variable, pero el O/E en el OOT es 0,72 en
  mujeres y 1,18 en hombres, con la misma tasa de aprobación (AIR 0,996). Con el mismo score,
  las mujeres impagan menos de lo previsto y los hombres, más.
  - No se puede corregir usando el sexo (prohibido).
  - Se vigila en la monitorización (§7): alerta si la brecha crece respecto a 1,6×; en el OOT
    no crece ninguna semana.
  - Cualquier mitigación (p. ej. variables proxy de la diferencia) requiere un análisis
    aparte.
- **Prueba de fuga por desfase de extracción sin poder concluyente:** las 21 sospechosas
  quedan fuera del champion por la ablación pre-registrada (ADR-008). El modelo con ellas es
  un challenger con 0,007 más de estabilidad OOT.
- **Fuentes que aparecen a mitad del periodo:** se entrena desde la semana 10, y las que aparecen
  después de la semana 15 se excluyen (por ejemplo `contractssum_5085716L`).

## 9. Consideraciones regulatorias
El scoring de solvencia de personas físicas se considera un sistema de alto riesgo en el AI Act
europeo. Este proyecto documenta explicabilidad, calibración, equidad y monitorización como
ejercicio, sin pretender cumplimiento formal.

## 10. Despliegue y validación (semana 6)
- **Registro → servicio:** `credit-risk export-serving --alias champion` resuelve el alias a
  una versión (`credit-risk-pd` v1) y exporta el modelo MLflow con su contrato:
  - cortes de la estrategia (PD ≤ 3,05 % aprobar, > 5,59 % denegar);
  - textos de los motivos y redacción de la carta;
  - perfil de nulos de entrada.

  La imagen Docker no lleva el modelo: lo monta, así que promover es mover el alias y volver
  a exportar.
- **API** (`serving/api.py`):
  - recibe los registros crudos, validados contra `artifacts/schema.json`;
  - calcula las variables con el pipeline de entrenamiento: misma PD, al bit, que el notebook
    de Kaggle en un caso real;
  - devuelve PD, score, decisión y reason codes (carta = registro).
  - Rechaza con 422 lo que se sale del contrato o del perfil de entrada.
- **Kaggle:** privado 0,403 / público 0,480, frente al techo honesto de ≈ 0,53. El test
  oculto se sale del perfil de entrada (ADR-011); el hueco restante es una issue abierta.
- **Validación independiente:** apto con condiciones ([informe](validation_report.md)):
  - recalibrar por evento antes de usar la PD en pricing;
  - resolver el uso de la edad;
  - control de entrada obligatorio;
  - ratificar la política 80/10.
