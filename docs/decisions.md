# Registro de decisiones (ADR)

Anota cada decisión importante con su motivo. En entrevistas, este fichero es oro:
demuestra criterio, no solo código.

## ADR-001 · Validación temporal con embargo
- **Fecha:** …
- **Contexto:** la métrica se calcula por semana y la población cambia con el tiempo.
- **Decisión:** folds *expanding window* por `WEEK_NUM` con 2 semanas de embargo y holdout OOT de 15 semanas.
- **Alternativas descartadas:** KFold aleatorio (sobreestima el rendimiento por fuga temporal).
- **Consecuencias:** menos datos en los primeros folds; estimación más realista.

## ADR-002 · Restricciones de monotonía en LightGBM
- **Decisión:** imponer monotonía en variables con relación de negocio clara.
- **Trade-off esperado:** posible pérdida pequeña de Gini a cambio de estabilidad y explicabilidad.

## ADR-003 · Eliminación de variables inestables (PSI > 0.25)
- **Estado:** sustituida por ADR-006 (el PSI entre dos mitades del periodo no distingue un cambio
  de cobertura de una deriva de valores, ni detecta relojes o fuga).

## ADR-004 · Calibración isotónica ajustada sobre OOF
- **Decisión:** calibrar con predicciones OOF, nunca con el OOT, para no contaminar la evaluación.
- **Enmienda (2026-12-09, D4 de ADR-005):** el OOF de calibración se restringe a las semanas
  `split.calibration_weeks` = 69–76 del desarrollo, ya con la tasa base post-COVID.

## ADR-005 · Política anti-fuga temporal y agregación de tablas depth 1/2
- **Fecha:** apertura 2026-12-07 · cierre 2026-12-09 · **Estado:** aceptada (agregación en dos
  niveles y ventanas por tabla: pendientes de la semana 2).
- **Contexto:** `aggregate_depth_table` filtraba la fuga con la primera columna de fecha de cada
  tabla, que depende del orden de las columnas y no de su significado. El EDA
  (`notebooks/01_eda.ipynb`, §c) cuantifica la información posterior a `date_decision`:
  - **Ventana de extracción de +14 días:** 35 fechas de evento o de actualización llegan hasta 14
    días después de la decisión, y 5 sellos de extracción caen exactamente a +14.
  - **Buró activo (`credit_bureau_a_1`):** fuga. Tasa de impago 9,58 % [9,20–9,97] con la fecha de
    impago a +1..14 días, frente a 6,81 % [6,51–7,12] a −14..0 (IC de Wilson al 95 %). La señal
    persiste en 10 de 13 campos de estado de esas filas.
  - **Historial de pagos (`credit_bureau_a_2`):** el 24,1 % de los meses de pago activos son
    posteriores a la decisión (hasta 12 meses). Con el mismo estado previo, tener DPD posterior sube
    el impago de 2,04 % a 5,24 % y de 4,90 % a 8,84 %. El corte sigue lotes de extracción: la media
    de meses posteriores va de 2 a 10 según la cohorte de semanas.
  - **Solicitudes previas:** 114.236 casos tienen solicitudes creadas después de la decisión.
  - **`static_0`:** las fechas de impago muestran recencia, no fuga (7,28 % frente a 7,39 %, con
    intervalos solapados).
  - **Centinelas:** como máximo 0,0012 % de las filas por columna.
- **Decisión:**
  1. **Dos modos en la config (`leakage.mode`). El champion es `strict`.**
     - `strict` usa solo información conocida en `date_decision`. La ventana de +14 días cuenta como
       fuga a efectos de producción. Anula las fechas de evento posteriores y aplica dos tipos de
       regla:
       - **`drop_rows_after` (la fila se descarta):** cuando contar la fila ya sería información
         del futuro. Afecta a las solicitudes de `applprev_1` creadas después (y sus hijas de
         `applprev_2`), a los meses de pago posteriores de `credit_bureau_a_2` (cada registro,
         activo o cerrado, por su propio mes; ver punto 7) y a las filas de Hacienda posteriores a
         su propia fecha de evento (`tax_registry_b_1`: `deductiondate_4917603D`;
         `tax_registry_c_1`: `processingdate_168D`).
       - **`null_if_after` (se anula el estado):** en `credit_bureau_a_1`, todos los campos de
         estado de la fila cuyo disparador (fecha o par año/mes) es posterior. Los atributos
         contractuales se conservan.
     - `competition` conserva la ventana tal y como la entrega Kaggle.
     - Cada modo escribe su propio fichero (`{split}_features_{mode}.parquet`) y se puede elegir con
       `--leakage-mode`.
  2. **Rol de cada fecha declarado en la config:**
     - `extraction`: sellos de consulta y de actualización. Se eliminan.
     - `contractual`: futuro legítimo, como un vencimiento. Se conserva; más allá de 30 años vista
       pasa a nulo.
     - `event`: el resto de fechas, incluidas las declaradas como pares año/mes.
  3. **`WEEK_NUM`, `MONTH` y cualquier fecha absoluta quedan prohibidos como feature.** Toda fecha se
     convierte en días (`<col>_days`) o meses (`<año>_months`) antes de la decisión.
     `select_model_features` lanza un error si sobrevive una fecha o un año o mes sin convertir.
     Motivo: el calendario de la muestra no existe en producción y el modelo aprendería la deriva,
     no el riesgo.
  4. **Centinelas (< 1901) → nulo.** Se añade un flag `<col>_is_sentinel` solo si afectan a más del
     1 % de las filas en train. La decisión se toma en train y se congela en `schema.json`, para que
     train, test y la API generen las mismas columnas. Hoy no hay ninguno.
  5. **Agregación:**
     - sin filtro de fuga propio, porque lo hace la política;
     - ventanas solo con una columna de referencia explícita (`window_col`, en días);
     - booleanas como 0/1;
     - `<tabla>_n_records = 0` para los casos sin registros.
  6. **Pares año/mes verificados por co-ocurrencia en los datos.** El diccionario intercambia las
     descripciones de `pmts_month_158T` y `pmts_month_706T`.
  7. **`credit_bureau_a_2` se separa en dos tablas lógicas** (`credit_bureau_a_2_active`,
     `credit_bureau_a_2_closed`; `data.record_splits` → `data.records`), y `strict` filtra cada
     registro por su propio par año/mes.
     - **Por qué:** cada fila física `(case_id, num_group1, num_group2)` junta dos registros sin
       relación entre sí: el mes *j* de un contrato activo y el mes *j* de un contrato cerrado.
       Comparten la posición, no el contrato. 36,6 M de las 188,3 M filas llevan los dos.
     - **Qué fallaba:** la regla anterior descartaba la fila si *cualquiera* de los dos meses era
       posterior a la decisión. Así se eliminaron 19,14 M filas, y con ellas **6.070.122 meses
       cerrados anteriores a la decisión** (el 3,8 % de los 158,7 M cerrados) cuyo único delito
       era compartir fila con un mes activo posterior. También se perdieron 100.477 meses activos
       anteriores que compartían fila con un cerrado posterior.
     - **Tras el cambio, solo se eliminan meses > `date_decision`:** 15.924.897 activos y
       3.357.316 cerrados, exactamente los que tienen su propio mes posterior. Los tests
       (`tests/test_records.py`) comprueban que lo eliminado coincide con los meses posteriores y
       que todo lo conservado es anterior o del mismo mes.
     - **Asignación de columnas:** por `feature_definitions` y co-ocurrencia. `validate_record_splits`
       falla si alguna columna queda sin asignar o en dos registros. La presencia de un registro se
       detecta con sus columnas no categóricas, porque las categóricas (`*M`) llevan el relleno
       `a55475b1` aunque el registro no exista (comprobado: 0 activos y 24 cerrados con
       categórica informada sin ninguna numérica).
     - **Efecto adicional:** `n_records` cuenta ahora meses de activos y de cerrados por separado,
       en vez de filas que mezclaban ambos.
- **Trade-off strict / competition:** `competition` tendrá probablemente más Gini medio, porque ve
  impagos ocurridos después de la decisión. Pero esa ganancia no existe en producción y la cantidad
  de "futuro" varía con la semana de extracción (de 12 a 0 meses en cada lote anual de
  `credit_bureau_a_2`; ver `02_temporal_drift` §a), lo que debería
  penalizar la **estabilidad**, que es justo lo que mide la métrica. Se entrenarán los dos modos con
  la misma validación (ADR-001) y se anotarán la diferencia de Gini medio, la pendiente y la
  `gini_stability`. Que `competition` gane en el leaderboard no cambia el champion.
- **Consecuencias y riesgos:**
  - **Cambio de tasa base en el OOT (D4):** 2,14 % frente a 3,26 % en desarrollo. Es un cambio de
    relación/tasa base, no de población (`02_temporal_drift` §c): el impago cae de golpe en las
    semanas 62–64 (marzo de 2020) dentro de cada producto, con la composición estable y el Gini
    intacto.
    - **Decisión:** la calibración se ajusta en las semanas **69–76 del desarrollo**
      (`split.calibration_weeks`), ya con la tasa base post-COVID, sobre predicciones OOF del
      último fold. **Nunca en el OOT**, que solo evalúa (`calibration_mask` falla si la ventana lo
      invade). Se reportará el ECE en el OOT antes y después.
    - **Qué mide cada cosa:** la métrica oficial (`gini_stability`: Gini semanal medio, su
      pendiente y la dispersión de sus residuos) **solo depende del orden de los scores dentro de
      cada semana**. Una recalibración monótona no la cambia. La calibración importa para el
      **uso de la PD**: pérdida esperada y provisiones, *pricing*, cortes de aprobación fijados en
      PD y comparabilidad con la tasa observada en el seguimiento. Por eso se elige y se reporta
      por separado.
  - **Hacienda:** la fecha de respuesta (+14 fijo) es un sello de extracción y no se usa como
    feature. El contenido se filtra por su propia fecha de evento: `strict` descarta 80.672 filas de
    `tax_registry_b_1` y 726.355 de `tax_registry_c_1` (79.247 casos se quedan sin datos de `c_1`).
    **`tax_registry_a_1` no tiene fecha de evento:** su única fecha, `recorddate_4527225D`, es
    siempre posterior a la decisión (el 97,6 % justo a +14). Se conserva bajo el supuesto de que
    describe deducciones anteriores a la consulta.
    → **Experimento abierto (semana 3), ablación:** `strict` con y sin `tax_registry_*`, con la
    misma validación; se comparan el Gini medio, la pendiente y la `gini_stability`. Si la
    ganancia viene de `a_1` y además se concentra en semanas concretas, se excluye. El supuesto
    queda recogido en `docs/model_card.md` (Limitaciones).
  - **Pérdida colateral en `credit_bureau_a_2`:** resuelta con el punto 7 (2026-12-09).
  - **Protocolo de ablación de la semana 3** (fijado el 2026-12-09, **antes** de ver resultados):
    - **Qué mide:** la ablación mide el **coste** de quitar una variable o bloque, no la fuga. Una
      variable con fuga también "funciona" en el OOT, porque el OOT tiene la misma estructura de
      extracción. Por eso una ganancia en el OOT no absuelve a una sospechosa.
    - **Métrica:** la métrica oficial (`gini_stability`) en el OOT, con la misma validación,
      semilla y lista de variables salvo el bloque ablacionado. Coste = estabilidad con el bloque
      − estabilidad sin él.
    - **Regla de decisión:**
      - Coste < 0,005 → el bloque queda **fuera del champion**: no compensa el riesgo.
      - Coste ≥ 0,005 → **champion sin el bloque** (`strict`) y **challenger con él**. El
        challenger se documenta en el model card como riesgo de modelo material, con la diferencia
        cuantificada (Gini medio, pendiente y estabilidad).
    - **Bloques:**
      1. las sospechosas de fuga por desfase (`review`/`fuga?`, ADR-006), empezando por
         `firstquarter_103L`;
      2. `tax_registry_*`, y `tax_registry_a_1` por separado;
      3. `train_from_week` = 0 sin el bloque `*_4187*` frente a `train_from_week` = 10 con él. Mide
         si 10 semanas más de historia valen más que el bloque de comportamiento de pago;
      4. `strict` frente a `competition`, solo como referencia: `competition` nunca es champion.
    - **Umbrales que no se tocan a posteriori:** la ventana mínima de 62 semanas (R4, ADR-006) se
      mantiene. El bloque `for*` de `static_cb_0`, con 61 semanas, queda fuera y no se recupera
      ajustando el umbral después de ver resultados.
  - **Pendiente, sin bloquear: validación adversarial solo de valores.** La adversarial de
    `02_temporal_drift` §d (AUC 0,98–0,996) mezcla dos señales: qué fuentes están informadas
    (cobertura) y qué valores toman. Versión propuesta: nulos → indicadores aparte; para cada
    variable, la comparación desarrollo/OOT solo entre casos donde la fuente existe; y AUC con y
    sin los indicadores. Así se separa "el periodo se nota en la disponibilidad" (R4, ADR-006) de
    "el periodo se nota en los valores" (deriva real).
  - **Agregación en dos niveles (pago → contrato → caso):** resuelta en ADR-007. **Pendiente:** la
    columna de ventana de las tablas depth 1 (hoy, agregación sin ventanas).
- **Evidencia:** `notebooks/01_eda.ipynb` §c, `notebooks/02_temporal_drift.ipynb` §a y §c.
  **Tests:** `tests/test_leakage.py`, `tests/test_records.py`.

## ADR-006 · Selección de variables por estabilidad temporal (R0–R7)
- **Fecha:** 2026-12-09 · **Estado:** aceptada. Hay una desviación de la regla R2 aprobada
  (sospecha de fuga → `review`) pendiente de confirmar.
- **Contexto:** ADR-003 descartaba por PSI entre dos mitades. Ese criterio mezcla tres cosas:
  - el cambio de cobertura, es decir, fuentes que nacen o mueren;
  - la deriva de los valores informados;
  - los relojes encubiertos.

  `02_temporal_drift` muestra que la inestabilidad dominante es de cobertura (AUC adversarial
  0,996).
- **Decisión:** `features/build.py::select_stable_features` lee `reports/feature_stability.csv`,
  calculado **solo con el desarrollo** (semanas 0–76), y aplica las reglas en este orden. La
  primera que decide gana.
  - **R0. Tiempo absoluto prohibido:** `select_model_features` excluye `WEEK_NUM`, `MONTH` y las
    fechas.
  - **Overrides** manuales (`features.selection.overrides`), siempre con su motivo.
  - **R1. Reloj encubierto:** una `*_days` o `*_months` con |ρ(mediana semanal, semana)| ≥ 0,8 y
    `psi_value_mean` ≥ 0,25 se descarta.
  - **R2. Estabilidad:**
    - se descartan `fuente_desaparece` y la deriva de valores (`psi_value_mean` ≥ 0,25; se usa
      el PSI de valores, no el que incluye nulos, que lo diluye cuando la cobertura es baja);
    - las alarmas `psi_max`, `psi_moderado` y `pierde_poder` se conservan con nota de
      monitorización.
  - **R3. Señal según el modelo:**
    - Scorecard: se descarta si Gini < 0,01 o si el signo es estable en menos del 75 % de las
      semanas, porque la WoE monotónica exige relación univariante.
    - GBDT: se descarta solo si no tiene señal **y** tiene alguna alarma de estabilidad. Sin
      alarma se conserva, porque puede aportar en interacción.
    - Ambos: Gini no estimable → se descarta.
  - **R4. Cobertura:** la ausencia ya es un indicador implícito en ambos modelos (tramo NaN de la
    WoE; nulos nativos de LightGBM). Ese indicador solo se acepta si su efecto se mantiene
    **dentro de la semana**: log OR de Mantel-Haenszel en las semanas con solapamiento (cobertura
    entre 5 % y 95 %, al menos 20 semanas), con retención ≥ 0,5 del efecto marginal.
    - Una fuente que **aparece** (pasa de 0 % a > 0 % de forma sostenida) no tiene solapamiento;
      su indicador sería un reloj. Por eso hay dos salidas:
      - se entrena desde la semana de aparición si quedan ≥ 62 semanas (n_folds·valid + gap +
        valid);
      - si no, se descarta.
    - Ejemplo: `contractssum_5085716L` aparece en la semana 74, a la vez que la caída de impago
      post-COVID.
  - **R5. Redundancia:** si |Spearman| ≥ 0,9, se conserva primero la que tiene `psi_max` < 0,25 y
    después la de mayor Gini.
  - **R6. Artefacto:** `artifacts/features_{leakage_mode}_{model_type}.json` contiene:
    - la lista de variables;
    - `train_from_week`;
    - la decisión de cada variable (regla, motivo, evidencia);
    - los umbrales usados;
    - el sha256 del CSV y de la configuración.

    `train.py` lo exige, no recalcula nada, filtra el desarrollo a `train_from_week` y falla si
    falta una variable.
  - **R7. Configuración:** los umbrales están en `features.selection` y `features.stability`. Hay
    un test por regla en `tests/test_build.py`.
- **Desviación de R2: sospecha de fuga → `review`.** La prueba de desfase se rediseñó sin
  tendencia: discontinuidad en el reinicio del lote (semana 54) frente a 34 cortes placebo. Falla
  las dos validaciones:
  - **Potencia:** ningún control de buró salta en `competition`.
  - **Especificidad:** 3 de 7 variables de la propia solicitud superan el umbral.

  La causa es que el reinicio coincide con el cambio de año. Descartar con ella eliminaría
  variables legítimas, como el importe solicitado. Por eso `lag_suspect_action: review`: las
  sospechosas se conservan con la nota "ablación de fuga en la semana 3". La defensa principal
  sigue siendo `strict` (ADR-005).
- **Resultado (strict):**
  - **Scorecard: 72 variables.**
    - drop: R1 3, R2 25, R3 70, R4 8, R5 14.
    - keep: R2 56, R4 16.
  - **GBDT: 84 variables.**
    - drop: R1 3, R2 25, R3 47, R4 14, R5 19.
    - keep: R2 67, R4 17.
  - `train_from_week` = 10 en ambos, por la aparición del bloque `*_4187*`.
  - AUC adversarial desarrollo/OOT con la lista GBDT: 0,89, frente a 0,996 con todas.
- **Casos frontera:** el bloque `for*` de `static_cb_0` aparece en la semana 16 y deja 61
  semanas, por debajo de las 62 necesarias, así que se descarta. Bajar `min_window_weeks` a 61 lo
  recuperaría, a costa de un pliegue de validación más corto.
- **Alcance:** solo variables estáticas (depth 0). Los agregados de profundidad necesitan su
  propia tabla de estabilidad (semana 2).
- **Evidencia:** `notebooks/02_temporal_drift.ipynb` §a, §b, §d y §e. **Tests:**
  `tests/test_build.py`, `tests/test_temporal.py`.

## ADR-007 · Agregación en dos niveles, pipeline por lotes y estabilidad de las agregadas
- **Fecha:** 2026-12-09 · **Estado:** aceptada.
- **Contexto:** las tablas depth 2 (`credit_bureau_a_2` activos/cerrados, `credit_bureau_b_2`,
  `applprev_2`, `person_2`) se agregaban en una sola pasada a nivel caso, mezclando contratos de
  distinta longitud. `credit_bureau_a_2` tiene 188 M de filas y la tabla de casos ~1.200
  columnas: no cabe en memoria (16 GB) ni para construirla ni para evaluarla.
- **Decisiones:**
  1. **Dos niveles** (`features.two_level`): por contrato (`num_group1`) se calculan:
     - nº de meses, max/media de cada numérica y nº de valores de cada categórica;
     - el rango temporal (registro más reciente y profundidad del historial);
     - para las columnas de morosidad: la cuota de meses con incidencia, la antigüedad de la
       última y el máximo en la ventana reciente (12 meses; 365 días en `b_2`).

     Por caso se calculan el max/media sobre contratos y el nº de contratos con incidencia.
  2. **Código de relleno `a55475b1` → nulo** (`data.missing_codes`): aparece aunque el registro
     no exista, así que no es una categoría.
  3. **Recuentos nulos, no 0, si el caso no tiene registros en la fuente.** En los datos no se
     distingue "sin historial" de "la fuente aún no se extraía".
     - **Evidencia:** `credit_bureau_a_2_closed_n_records` es 0 en todos los casos antes de la
       semana 21 y > 0 en el 90 % después. Con 0, ese recuento era un reloj que R4 no veía
       (no hay nulos) y el PSI tampoco (los deciles de una referencia casi toda a 0 colapsan
       en un solo tramo).
     - Con nulo, la cobertura lo detecta, y los modelos conservan la información en el tramo
       NaN de la WoE y en los nulos nativos de LightGBM.
  4. **Pipeline por lotes de `case_id`** (`features.case_batches` = 8): la política anti-fuga y
     los agregados de un caso solo dependen de sus filas. Cada lote se procesa por separado y el
     dataset se escribe en partes: `data/processed/{split}_features_{modo}/part-*.parquet`, con
     las agregadas en Float32. El tiempo es de 77 s para train y test, y el pico de memoria,
     de unos 1,5 GB.
  5. **Estabilidad de las agregadas** (`credit-risk stability` →
     `reports/feature_stability_agg.csv`):
     - es el mismo cálculo que `02_temporal_drift` §b, por lotes de 60 columnas;
     - solo usa semanas de desarrollo;
     - la prueba de desfase se hace solo en `strict` y no decide nada (ADR-006).

     `select-features` une los dos informes y aplica R0–R7 a todas las variables. R5 lee del
     dataset solo las supervivientes, en una submuestra de 200.000 filas.
  6. **MLflow en SQLite** (`sqlite:///mlflow.db`, artefactos en `mlartifacts/`): MLflow 3.18
     retira el backend de ficheros `./mlruns`. Cada run registra parámetros, métricas, Gini
     semanal del OOT, la lista de features y su sha256. El resumen versionado se guarda en
     `reports/metrics/<modelo>_<modo>.json`.
- **Resultados (strict):**
  - **Agregadas:** 919 variables, con 368 drop, 307 review y 244 keep.
  - **Historial de contratos cerrados (`a_2_closed`):** cobertura del 4 % en la referencia y del
    90 % al final; aparece en la semana 21. Tiene Gini 0,39, pero la retención del efecto de
    disponibilidad dentro de la semana es −2,4: el efecto marginal se invierte dentro de la
    semana, así que el indicador sería un reloj.
    - R4 lo descarta entero: la ventana desde la semana 21 deja 56 semanas, menos de 62.
    - Lo mismo ocurre con `credit_bureau_b_1/b_2` (semana 16, 61 semanas) y con 65 agregadas
      de `credit_bureau_a_1` que aparecen en la semana 21.
  - **Listas:** 186 variables en la scorecard y 240 en el GBDT (antes, 72 y 84 solo con
    estáticas). `train_from_week` = 10.
  - **Scorecard baseline (OOT):**
    - estabilidad 0,507, Gini medio 0,530, AUC 0,772;
    - ECE de 0,0080 a 0,0028 y O/E de 0,73 a 1,07 tras la recalibración Platt en las semanas
      69–76.
- **Pendiente (semana 3):**
  - **Signos de la scorecard:** 7 de los 25 coeficientes sobre WoE son positivos (signo
    contraintuitivo por colinealidad). Hay que filtrar por signo o forzar WoE monótona
    (`woe.monotonic` aún no se aplica).
  - **Predicción del OOT:** hoy es la media de las PD de los folds, mientras que el calibrador
    se ajusta sobre el OOF de un solo fold. La alternativa es reentrenar en todo el desarrollo.
  - **Ventanas de las tablas depth 1.**
  - **El protocolo de ablación de ADR-005.**
- **Tests:** `tests/test_aggregate.py` (dos niveles, códigos de relleno, recuentos nulos) y
  `tests/test_train.py` (scorecard de extremo a extremo con cambio de prior y MLflow, y
  estabilidad por lotes igual a una sola pasada).
