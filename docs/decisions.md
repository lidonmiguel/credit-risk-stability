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
- **Enmienda (2026-12-11, ADR-008):** las restricciones ya no se escriben a mano: se derivan de
  la dirección de la WoE monótona, solo para tendencias claras y estables.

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
  3. **Recuentos (nº de registros, de contratos, de contratos con incidencia):**
     - **nulo** si el `case_id` no aparece en la tabla **física** de origen;
     - **0** si aparece pero el subconjunto queda vacío (otro tipo de registro, o filas
       descartadas por `strict`): la fuente se consultó y no hay registros de ese tipo.

     El resto de agregados (medias, máximos…) son siempre nulos sin registros.
     - Primera versión (todo a 0): `credit_bureau_a_2_closed_n_records` era 0 en todos los casos
       antes de la semana 21 y un reloj invisible para R4 (no hay nulos).
     - **Consecuencia de la regla, medida:** antes de la semana 21 los casos con meses activos
       siguen teniendo recuento cerrado 0. Entre los casos con valor,
       `..._closed_pmts_dpd_303P_n_groups_pos` es 0 en el 96 % de la referencia y en el 32 % al
       final. R4 no lo ve (no son nulos) y el PSI de valores da 0,0: los deciles de una
       referencia que es una masa puntual colapsan en un solo tramo, que también recoge los
       positivos. Pasa lo mismo con `applprev_1_postype_4733339M_nunique` (1 en el 100 % → 30 %).
     - **Resuelto (aprobado el 2026-12-11), PSI con tramos propios para las masas puntuales**
       (`monitoring.temporal._bin_numeric`), sin overrides manuales:
       - todo valor con ≥ 1/`psi_bins` de la referencia tiene su propio tramo;
       - la parte continua restante se reparte por cuantiles;
       - las variables con ≤ `psi_bins` valores distintos usan PSI categórico (más un tramo
         "otro valor").

       Ambos relojes caen ahora por R2 (`psi_mean`, `psi_max`). El test
       `test_point_mass_clocks_drop_by_r2_without_overrides` lo comprueba sin overrides.
     - **Efecto al regenerar las dos tablas:**
       - Estáticas: 1 cambio de flag de 201. `pmtnum_254L` pasa de review a drop (Gini 0,11;
         PSI medio de 0,250 a 0,268, justo por encima del umbral).
       - Agregadas: 7 cambios de 919 (376 drop, 303 review, 240 keep).
         - Pasan de review a drop los 2 relojes y 3 variables más del historial cerrado
           (`a_2_closed_n_max` y `pmts_year_507T_months_{min,max}_max`).
         - Pasan de keep a review `applprev_1_rejectreason_755M_nunique` y
           `deposit_1_contractenddate_991D_days_sum`.
       - Ninguna variable con Gini ≥ 0,20 pasa a drop: el máximo es 0,17.
     - **Defecto destapado al regenerar, corregido: el desempate de R5.** Entre duplicados
       exactos (mismo Gini, |ρ| = 1, p. ej. `person_1_birth_259D_days_min`, `_max` y `_sum` cuando hay
       una sola persona por caso), el ganador dependía del orden de las filas del informe.
       - Ahora desempata por nombre (`test_r5_tie_break_does_not_depend_on_report_order`).
       - 2 de las 25 variables de la scorecard cambian de nombre, no de valores, y por eso se
         reentrena.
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
- **R1 en agregadas:** `calendar_trend` solo se calculaba para nombres que terminaban en
  `_days`/`_months`, así que los agregados (`*_days_mean`, `*_days_sum`…) nunca se evaluaban.
  `is_relative_time` reconoce el sufijo en cualquier posición. Con ello, R1 descarta 12 relojes
  agregados más: las fechas de apertura y de vencimiento de `debitcard_1` y `deposit_1`.
- **Protocolo del modelo final (decisión):**
  - **Modelo final:** entrenado en las semanas 10–66, con embargo de 2 semanas (67–68).
  - **Calibrador (Platt):** ajustado en 69–76 con los scores de **ese** modelo, en semanas
    que no ha visto.
  - **OOT:** puntuado con ambos; la métrica oficial, sobre el score bruto.
  - **Folds temporales:** quedan para los hiperparámetros y la varianza (AUC OOF y su
    desviación entre folds). Ya no puntúan el OOT.
  - **Por qué:** la versión anterior promediaba las PD de los 5 folds pero calibraba con el
    OOF de uno solo, así que el calibrador no veía el score que corregía.
  - **Envío a Kaggle:** el reentreno con más semanas es solo para eso y se documentará aparte.
- **Scorecard publicable** (`configs/model_scorecard.yaml`): no puede tener signos
  contraintuitivos.
  1. **WoE monótona:** tramos por cuantiles, fusión de los tramos con menos del 5 % y PAV
     sobre la tasa de impago, en la dirección de la tendencia. El nulo es un tramo propio,
     fuera de la monotonía.
  2. **Correlación entre WoE:** |ρ| > 0,7 descarta la de menor IV (69 descartadas).
  3. **VIF < 5:** tras el filtro de correlación no hizo falta quitar ninguna.
  4. **Stepwise forward por IV:** entra si LR ≥ 3,84 y **todos** los coeficientes del modelo
     resultante son negativos (WoE = ln(%buenos/%malos)). 18 rechazadas por invertir un signo
     (12 por invertir el de `maxdpdlast…`), 1 por no mejorar la verosimilitud y 17 por el tope
     de 25. El ajuste final verifica los signos y falla si alguno es ≥ 0.
- **Coste de la scorecard publicable** (mismo OOT, misma lista de 186 variables):

  | Versión | Estab. OOT | Gini medio OOT | AUC OOT | Estab. OOF | Coef. con signo invertido |
  |---|---|---|---|---|---|
  | Anterior (media de folds; top-25 por IV) | 0,507 | 0,530 | 0,772 | 0,458 | 6/25 |
  | Sin restricciones, protocolo nuevo | 0,496 | 0,519 | 0,766 | 0,458 | 5/25 |
  | **Publicable** | **0,568** | **0,586** | **0,798** | **0,508** | **0/25** |

  - **Las restricciones no cuestan, ganan:** +0,072 de estabilidad en el OOT. Las 25 de mayor
    IV eran casi todas variantes de DPD muy correlacionadas, con poca información nueva entre
    ellas. Los filtros obligan a combinar familias distintas: edad, antigüedad laboral,
    prolongaciones, saldo residual, historial de solicitudes.
  - **El protocolo nuevo cuesta −0,011:** un único modelo entrenado hasta la semana 66, frente
    a la media de 5 modelos.
- **Binning unificado (2026-12-13):** la WoE y el PSI usan la misma función,
  `features.binning.fit_bins`:
  - **Partición:** cada masa ≥ 1/`n_bins` tiene su propio tramo, el resto va por cuantiles, y
    con baja cardinalidad se usa un tramo por valor más uno de "otro".
  - **Por qué:** si la WoE y el PSI trameaban distinto, una variable podía parecer estable con
    unos tramos que la WoE no usaba. Además, con deciles una binaria con un 80 % de ceros caía
    en un único tramo, con IV ≈ 0.
  - **Las tablas de estabilidad no cambian:** la partición coincide con la del PSI ya aprobado,
    comprobado en 3.000 casos aleatorios.
  - **Antes y después** (mismo OOT, misma lista de 186 variables):

  | Versión | Binning | Estab. OOT | Gini medio OOT | AUC OOT | Estab. OOF | AUC OOF (sd) | ECE OOT | O/E OOT | Signo invertido |
  |---|---|---|---|---|---|---|---|---|---|
  | Sin restricciones | deciles | 0,496 | 0,519 | 0,766 | 0,458 | — | — | — | 5/25 |
  | Sin restricciones | **unificado** | **0,532** | 0,553 | 0,782 | 0,484 | — | — | — | 4/25 |
  | Publicable | deciles | 0,568 | 0,586 | 0,798 | 0,508 | 0,768 (0,013) | 0,0044 | 0,84 | 0/25 |
  | **Publicable** | **unificado** | **0,564** | **0,584** | **0,797** | **0,496** | 0,762 (0,018) | 0,0051 | 0,82 | **0/25** |

  - **Sin restricciones gana +0,036.** Con un tramo propio para el 0, las variables de mora
    (casi todo ceros) separan "ninguna" de "alguna" y su IV ordena mejor.
  - **La publicable pierde 0,004 en el OOT y 0,012 en el OOF.** Es un cambio de selección, no
    de calidad de los tramos. Con los nuevos IV, el stepwise toma otro camino:
    - salen 4 de 25 variables (`applprev_1_maxdpdtolerance_577P_min`,
      `credit_bureau_a_1_residualamount_856A_min`, `numinstpaidearly3d_3546850L` y
      `applprev_1_credacc_actualbalance_314A_sum`);
    - entran otras 4 (`datelastinstal40dpd_247D_days`, `applications30d_658L`,
      `numcontrs3months_479L` y `credit_bureau_a_1_instlamount_768A_min`);
    - 19 candidatas se rechazan por invertir un signo, frente a 17 antes.
  - **Ganancia de gobierno, actualizada:** de +0,072 a +0,032 (0,532 → 0,564). La conclusión
    se mantiene: con restricciones la estabilidad es mayor, aunque la ventaja es menor de lo
    que parecía. Parte de la ganancia anterior compensaba un binning peor.
  - **Se acepta la versión unificada** pese a −0,004. Una única definición de tramo para
    monitorizar y modelizar vale más que una diferencia que está dentro del ruido (la sd de
    los folds es 0,018).
  - **Restricciones del GBDT:** `features/monotone.py` usa los mismos tramos y la WoE monótona
    real. Cambian 18 de 236 restricciones y quedan 131 activas (antes 135). Las binarias raras
    (< 5 % de unos) se funden en un único grupo y quedan libres; las variables con masa en el 0
    ganan tendencia clara. El champion se reentrena con ellas (ADR-008).
- **Calibración en el OOT:** el ECE baja de 0,0092 a 0,0044, pero el O/E queda en 0,84: el impago
  sigue bajando después de la ventana de calibración (O/E 1,00 en 69–76). Hay que monitorizarlo
  y recalibrar periódicamente (semana 5). Con el binning unificado: ECE 0,0051 y O/E 0,82.
- **Resultados (strict):**
  - **Agregadas:** 919 variables, con 376 drop, 303 review y 240 keep (con el PSI de masas puntuales).
  - **Listas:** 186 variables en la scorecard y 236 en el GBDT; `train_from_week` = 10.
  - **Historial cerrado (`a_2_closed`):** cobertura del 4 % en la referencia y del 90 % al
    final, apareciendo en la semana 21. R4 lo descarta (56 semanas < 62), salvo el recuento ya
    comentado.
- **Pendiente:**
  - Ventanas de las tablas depth 1.
  - ~~Protocolo de ablación de ADR-005 (semana 3)~~: resuelto en ADR-008.
  - **Fairness:** las dos variables con más peso son la edad (`person_1_birth_259D_days_max`)
    y la antigüedad laboral. Hay que revisarlas en el análisis de la semana 4.
- **Tests:**
  - `tests/test_aggregate.py`: dos niveles, códigos de relleno, recuentos nulos frente a 0.
  - `tests/test_models.py`: WoE monótona, el problema de signo sin restricciones, la
    scorecard publicable con todos los signos negativos y el VIF.
  - `tests/test_train.py`: modelo final 10–66, calibrador sobre sus scores, MLflow y
    estabilidad por lotes.
  - `tests/test_build.py`: R1 en agregadas.

## ADR-008 · LightGBM monotónico, tuning por estabilidad y ablación pre-registrada
- **Fecha:** 2026-12-11 · **Estado:** aceptada.
- **Contexto:** semana 3, en modo `strict` y con el mismo protocolo que ADR-007:
  - modelo final entrenado en 10–66;
  - calibrador Platt ajustado en 69–76 con sus scores;
  - OOT 77–91 solo para evaluar;
  - folds solo para varianza e hiperparámetros.

  Las restricciones de monotonía de ADR-002 citaban variables que no existen en el dataset.
- **Decisiones:**
  1. **Restricciones de monotonía derivadas, no escritas a mano**
     (`features/monotone.py`, `features.monotone`).
     - **Dirección:** la de la WoE monótona de cada variable, calculada con los casos
       informados. Una variable con ≤ 10 valores distintos usa un tramo por valor; los
       cuantiles meterían una binaria con 80 % de ceros en un único tramo.
     - **Solo tendencias claras:** Spearman ponderado entre el orden de los tramos (antes de
       PAV) y la tasa de impago con |ρ| ≥ 0,8, y la misma dirección en los 4 bloques
       temporales de 10–66.
     - **Ventana:** solo las semanas del modelo final, nunca la calibración ni el OOT.
     - **Dónde vive:** el vector, alineado con `features`, y la evidencia de cada variable están
       en `artifacts/features_strict_gbdt.json`. La config del modelo lo lee con
       `monotone_constraints: auto`.
     - **Resultado:** de 236 variables, 135 restringidas (79 crecientes y 56 decrecientes).
       Quedan libres 70 por tendencia débil (forma de U o plana), 10 cuya dirección cambia en
       el tiempo y 21 sin tramos (un único valor informado, cuya señal está en el nulo).
     - **Por qué:** una restricción bien puesta regulariza y hace explicable el modelo ("más
       mora, más riesgo"). Una mal puesta es una hipótesis falsa que el modelo no puede
       corregir, por eso solo se aplican las claras y estables.
     - **Coste medido** (LightGBM tuneado, 236 variables, con y sin restricciones,
       `configs/model_lgbm_tuned_nomono.yaml`):
       - estabilidad OOT 0,6734 con restricciones frente a 0,6713 sin ellas (+0,0021), con
         residuos semanales menores (0,034 frente a 0,038) y el mismo Gini medio (0,691 frente
         a 0,690);
       - en el OOF cuestan −0,0045 (0,622 frente a 0,626).

       Pierden un poco dentro de la muestra y ganan un poco fuera de ella, el trade-off que
       anticipaba ADR-002. Las diferencias son pequeñas: el argumento principal es la
       explicabilidad sin coste de discriminación.
  2. **Tuning con Optuna sobre los folds temporales** (`credit-risk tune`,
     `models/tune.py`).
     - **Objetivo:** `oof_stability`, la métrica oficial sobre las predicciones OOF de los 5
       folds desde la semana 10.
     - **Muestreo:** TPE con semilla, poda por mediana tras cada fold y como mucho 50 trials.
       Los trials usan una submuestra sistemática de 500.000 casos; el modelo final se
       reentrena con todos.
     - **Trazabilidad:** un run padre en MLflow y un run anidado por trial.
     - **Resultado:** 19 trials completos y 31 podados, en 6,6 h. El mejor (trial 28) da 0,6151
       en la submuestra, con un rango de 0,609 a 0,615 entre los completos.
     - **Configuración ganadora:** árboles grandes pero muy regularizados (`num_leaves` 142,
       `min_child_samples` 2175, `feature_fraction` 0,29, L1 3,9).
     - **Ganancia con todos los casos frente a la config base:** +0,0004 de estabilidad OOT,
       dentro del ruido. El tuning no compensa su coste aquí: la estabilidad la deciden la
       selección de variables y las restricciones, no los hiperparámetros.
  3. **Ablación según el protocolo de ADR-005** (`configs/ablation.yaml`, `credit-risk
     ablate`).
     - **Cómo se compara:** cada bloque frente a la referencia (LightGBM tuneado con las 236
       variables), con la misma semilla, folds, modelo final y calibrador.
     - **Coste:** estabilidad OOT de la referencia (0,6734) − estabilidad sin el bloque.

     | Bloque | Variables | Estab. OOT sin el bloque | Gini medio | Coste | Regla de ADR-005 |
     |---|---|---|---|---|---|
     | `firstquarter_103L` | 1 | 0,6735 | 0,6900 | −0,0001 | fuera del champion |
     | Sospechosas de desfase (`review`/`fuga?`) | 21 | 0,6653 | 0,6821 | **+0,0081** | champion sin ellas; challenger con ellas |
     | `tax_registry_*` | 0 | — | — | 0 | no está en el modelo (R0–R7 la quitaron) |
     | `tax_registry_a_1` | 0 | — | — | 0 | ídem |
     | Semana 0 sin `*_4187*` frente a semana 10 con él | 6 | 0,6732 | 0,6895 | +0,0001 | bloque fuera del champion |

     - **El bloque 3, tal como se pre-registró, no es una configuración válida para R4.** Con
       `train_from_week` = 0 entran variables que no existen hasta la semana 1, 3 o 10 (por
       ejemplo `datelastinstal40dpd_247D_days`, que no pertenece a `*_4187*`). Se ejecutó tal
       cual, para no cambiar el protocolo después de ver resultados, y su conclusión se lee
       así: 10 semanas más de historia y el bloque `*_4187*` valen lo mismo (0,0001).
     - **Para el champion manda R4 sobre las variables que quedan:** sin `*_4187*`,
       `datelastinstal40dpd_247D_days` sigue fijando la semana 10.
     - **Bloque 4 (`strict` frente a `competition`):** ejecutado el 2026-12-13, sin tuning:
       hiperparámetros y lista de 209 variables del champion, dataset reconstruido en modo
       `competition`. Ver la tabla «Bloque 4» más abajo.
  4. **Champion y challenger** (aplicando la regla, sin reinterpretarla):
     - **Champion:** `lgbm_champion` (`configs/model_lgbm_champion.yaml`: hiperparámetros de
       `lgbm_tuned` con `exclude: ['@lag_suspects', '*_4187*']`), `strict`, 209 variables,
       desde la semana 10, con 114 restricciones de monotonía activas. Métricas en
       `reports/metrics/lgbm_champion_strict.json`. Reentrenado dos veces en la semana 4:
       tras unificar el binning (ADR-007, 18 de las 236 direcciones cambian; 0,6656 → 0,6665)
       y con el método de monotonía `basic` en lugar de `advanced` (ADR-009; 0,6665 → 0,6660),
       porque `advanced` no garantizaba la monotonía de la predicción.
     - **Challenger:** `lgbm_tuned` con las 236 variables. Es **riesgo de modelo material**
       documentado: +0,0078 de estabilidad OOT, +0,0076 de Gini medio, pendiente −0,0003 y
       +0,0038 de AUC. Se paga con 21 variables cuya fuga por desfase de extracción no se pudo
       descartar (ADR-006).
     - Las sospechosas suben la métrica, y eso **no las absuelve**: el OOT tiene la misma
       estructura de extracción que el desarrollo (ADR-005).
- **Comparación en el OOT** (77–91; ECE y O/E tras recalibrar, entre paréntesis antes):

  | | Scorecard | LightGBM base | LightGBM tuneado (challenger) | **Champion** |
  |---|---|---|---|---|
  | Variables | 25 | 236 | 236 | 209 |
  | AUC | 0,797 | 0,849 | 0,850 | 0,846 |
  | Gini medio | 0,584 | 0,690 | 0,691 | 0,683 |
  | Pendiente | +0,0045 | +0,0022 | +0,0024 | +0,0028 |
  | Estabilidad | 0,564 | 0,673 | 0,673 | **0,666** |
  | ECE | 0,0051 (0,0100) | 0,0033 (0,0094) | 0,0034 (0,0097) | 0,0029 (0,0092) |
  | O/E | 0,82 (0,68) | 0,87 (0,69) | 0,86 (0,69) | 0,88 (0,70) |
  | AUC OOF (sd folds) | 0,762 (0,018) | 0,823 (0,009) | 0,823 (0,009) | 0,819 (0,008) |
  | Estabilidad OOF | 0,496 | 0,621 | 0,622 | 0,614 |

  Scorecard y champion, de la semana 4 (binning unificado; champion con monotonía
  `basic`). LightGBM base y tuneado, de la semana 3, con `advanced`: su monotonía no
  está garantizada (ADR-009), pero sus conclusiones de ablación se comparan en igualdad de
  condiciones.

  - **El champion GBDT supera a la scorecard en 0,102 de estabilidad OOT.** La ventaja viene
    del Gini (+0,10), no de una pendiente mejor: ambas pendientes son positivas, porque el
    post-COVID es más fácil de discriminar (ADR-007).
  - **Calibración:** igual que en la scorecard. El O/E queda en 0,87 tras recalibrar, porque el
    impago sigue cayendo después de 69–76. Esto confirma el challenger de recalibración en
    ventana móvil de la semana 5.
- **Bloque 4: `strict` frente a `competition`** (champion sin tuning adicional; OOT 77–91):

  | | `strict` (champion) | `competition` | Δ |
  |---|---|---|---|
  | AUC OOT | 0,8454 | 0,8464 | +0,0010 |
  | Gini medio OOT | 0,6826 | 0,6855 | +0,0029 |
  | Pendiente OOT | +0,0028 | +0,0022 | −0,0006 |
  | Estabilidad OOT | 0,6660 | 0,6690 | **+0,0030** |
  | AUC OOF (sd folds) | 0,8186 (0,0082) | 0,8195 (0,0083) | +0,0009 |
  | Estabilidad OOF | 0,6144 | 0,6151 | +0,0007 |
  | O/E OOT recalibrado | 0,883 | 0,882 | — |

  - **La política de fechas vale +0,003 en el OOT y +0,001 en los folds.** El modo
    `competition` cambia el valor de 103 de las 209 variables (hasta un 20 % de los casos en
    `applprev_1_dtlastpmtallstes`), pero el efecto en la métrica es del orden de la
    variabilidad entre folds (sd del AUC ≈ 0,008).
  - **Limitación:** se reutiliza la lista de variables seleccionada en `strict`, así que se
    aísla el efecto de los valores y no el de la selección.
  - **Decisión:** el champion sigue en `strict`. 0,003 no compensa usar información que, en
    producción, podría no estar disponible en la fecha de decisión (ADR-005).
- **Pendiente:**
  - Recalibración en ventana móvil (semana 5).
  - La ablación de la edad pasó a ADR-009.
- **Tests:**
  - `tests/test_monotone.py`: direcciones solo para tendencias claras y estables, U, cambio de
    signo, binarias y vector alineado en el artefacto.
  - `tests/test_train.py`:
    - LightGBM de extremo a extremo con `auto` y booleanas con nulos;
    - monotonía de la predicción;
    - tuning con trials anidados en MLflow y el límite de 50;
    - regla de ablación y resolución de `@lag_suspects`.

## ADR-009 · Explicabilidad, monotonía verificada, equidad y estrategia de decisión
- **Fecha:** 2026-12-13; decisiones del 2026-12-14 · **Estado:** aceptada. El uso de la edad
  está **pendiente de cumplimiento normativo**.
- **Contexto:** semana 4, sobre el champion `strict` de ADR-008. Notebooks 05–07; métricas en
  el OOT 77–91 con la PD recalibrada.
- **Decisiones:**
  1. **Atributos protegidos fuera por regla, no por azar (R0).**
     - **Problema:** `sex_738L` y `gender_992L` quedaban fuera por R3/R5, es decir, por
       casualidad.
     - **Regla:** `features.selection.protected_attributes` los excluye antes de cualquier otra
       regla. `select_model_features` lanza `ForbiddenFeatureError` si alguno llega al modelo.
       Cubre también las agregadas (`person_1_sex_738L_*`).
     - **Test:** `test_sex_is_never_a_feature` comprueba la config, los dos artefactos, la
       decisión R0 y la excepción.
     - **La edad no es atributo protegido en la config:** se mide su impacto (punto 5).
     - **`incometype_1044T`:** incluye categorías de discapacidad (`HANDICAPPED_*`). Solo
       entraba como `person_1_incometype_1044T_nunique`, que R5 descarta. Se usa únicamente
       para medir equidad.
  2. **Explicabilidad:**
     - **SHAP global:** se calcula en log-odds sin calibrar, con las contribuciones nativas de
       LightGBM (`pred_contrib`, TreeSHAP exacto). La aditividad se verifica: error máximo
       6e-13.
     - **Reason codes:** las 4 mayores contribuciones **positivas** (las que aumentan el riesgo)
       de cada solicitud. Se traducen con `feature_definitions.csv`, con el par
       `pmts_month_158T` ↔ `pmts_month_706T` corregido, y con la tabla, la agregación y la
       unidad de cada variable derivada (`explain/describe.py`).
     - **Cobertura:** el 100 % de las denegaciones del OOT tiene 4 motivos.
     - **La edad aparece como primer motivo en el 2 % de las denegaciones.**
     - **Decisión (2026-12-14): la carta no oculta motivos.** Los reason codes de la carta son
       los mismos del registro interno, en el mismo orden (`reason_record` →
       `letter_reasons`).
       - Solo puede cambiar la redacción, a un texto neutro (`explain.reason_wording`; p. ej.
         «Edad del solicitante»).
       - No existe lista para ocultar motivos, y una redacción vacía lanza un error.
       - Si un motivo no se puede mostrar, se escala a cumplimiento como cuestión sobre la
         **variable** (¿debe estar en el modelo?), no se filtra en la carta.
       - **Por qué:** filtrar daría al cliente una explicación distinta de la decisión real.
         Además, ocultaría al validador justo los motivos problemáticos.
       - **Test:** `test_letter_has_exactly_the_internal_reasons_including_age`.
  3. **Monotonía verificada sobre las predicciones, no sobre la config.**
     - **Verificación:** `check_monotone` recorre curvas ICE sobre 25 cuantiles de cada
       variable restringida, en 2.000 casos del OOT. El grid excluye el NaN: la monotonía solo
       se define entre valores numéricos.
     - **Criterio:** un paso del margen (log-odds) en contra de la restricción mayor que la
       tolerancia de 1e-9 cuenta como violación. El notebook 05 falla si hay alguna.
     - **Magnitud en el champion de la semana 3** (`advanced`, 438 árboles):

       | Método | Variables con violación | Peor paso (log-odds) |
       |---|---|---|
       | `advanced` | 102 de 114 | 0,042, con mediana de ~0,012 entre las variables afectadas |
       | `intermediate` | 6 | 0,0016–0,0061 |
       | `basic` | 0 | — |

       Son siete órdenes de magnitud por encima de la tolerancia, así que no es ruido de coma
       flotante. Un árbol solo (el primero) ya baja 0,042 al pasar
       `maxdbddpdtollast12m_3658940P` de 5 a 9 con restricción +1.
     - **Las violaciones se dan entre valores numéricos, no en la transición a NaN.** Lo que
       las dispara son los NaN **del entrenamiento**, en cualquier variable:
       - con el champion en 300.000 casos y 60 árboles, rellenar los NaN con −1e9 las elimina
         todas (46 → 0 variables);
       - quitar L1/L2, `min_split_gain`, `feature_fraction` o el bagging no las elimina, ni
         cambiar `num_leaves` o `max_bin`.
     - **Reproducción mínima sintética** (`scripts/repro_lgbm_monotone.py`): dos variables, +1
       en `x0`, `x1` libre con un 30 % de NaN; 10 semillas, 20 árboles, 400 filas.

       | Método | Filas con violación (x1 NaN) | Filas con violación (x1 numérico) | Peor paso |
       |---|---|---|---|
       | `advanced` | 115 / 1.202 | 1.785 / 2.798 | 0,25 |
       | `intermediate` | 110 / 1.202 | 0 / 2.798 | 0,011 |
       | `basic` | 0 | 0 | — |

       Sin NaN, ningún método viola. `advanced` falla para cualquier fila e `intermediate`,
       solo para las filas que siguen la rama del valor ausente.
     - **Es un bug conocido de LightGBM, no nuevo:**
       - issues abiertas lightgbm-org/LightGBM #5358 (2022) y #6155 (2023);
       - PR #7565, abierta el 2026-12-03 y aún sin fusionar.

       La causa, según la PR: las divisiones con valores ausentes mandan el NaN a su lado por
       defecto, pero el código de `intermediate`/`advanced` usa el umbral para acotar los
       hijos y decidir qué hojas son adyacentes. El test de monotonía de LightGBM no lo detecta
       porque usa `use_missing: False`. Nuestra reproducción coincide con esa descripción.
     - **Decisión:** `MONOTONE_METHOD = "basic"` en `models/gbdt.py`, con un test que impide
       volver atrás. Coste: 0,0005 de estabilidad OOT (0,6665 → 0,6660) y 0 de AUC. Con
       `basic`, 0 violaciones. Se revisará cuando la PR #7565 se publique en una versión.
     - **Alternativa descartada:** imputar los NaN para poder usar `advanced`. Mezclaría
       «sin historial» con un valor extremo, cambiaría el modelo y su estabilidad, y `basic` ya
       resuelve el problema sin coste.
     - **El reentrenamiento afecta al champion, al bloque 4 y al modelo sin edad.** Las
       ablaciones y el challenger de la semana 3 siguen con `advanced`. Como todos sus bloques
       usan el mismo método, sus diferencias siguen siendo comparables.
  4. **Equidad** (`evaluation/fairness.py`, notebook 06). Por grupo, al corte de negocio se
     miden:
     - n y tasa de impago;
     - tasa de aprobación y AIR (frente al grupo más aprobado con n ≥ 500; alerta si < 0,8);
     - bad-approved (aprobados entre los malos);
     - good-rejected (rechazados entre los buenos);
     - impago de los aprobados;
     - O/E;
     - AUC.

     Los grupos salen de `person_1` (titular, `num_group1 = 0`): edad en la fecha de decisión,
     sexo y tipo de ingresos.

     | Grupo | AIR | Impago real | O/E | Lectura |
     |---|---|---|---|---|
     | < 25 | **0,73** | 6,1 % | 1,47 | AIR bajo justificado por riesgo; el modelo incluso lo subestima |
     | 25–34 | **0,80** | 3,0 % | 0,88 | En el umbral |
     | 35–64 | 0,88–0,98 | 1,4–2,2 % | 0,79–0,84 | — |
     | 65+ | 1,00 | 1,3 % | 0,83 | Referencia |
     | Mujeres | 1,00 | 1,8 % | **0,72** | Misma aprobación; riesgo sobreestimado |
     | Hombres | 1,00 | 2,8 % | **1,18** | Riesgo subestimado |
     | Tipo de ingresos (n ≥ 500) | ≥ 0,87 | 1,3–2,9 % | 0,69–1,10 | Sin alertas |

     - **Sexo:** el modelo no lo usa, pero la calibración no es igual por grupo. Es la
       consecuencia conocida de la «equidad por desconocimiento»: hombres y mujeres se aprueban
       igual aunque su riesgo real difiere. **No se corrige introduciendo el sexo,** porque está
       prohibido. Se añade a la monitorización (semana 5): O/E por sexo con alerta si la
       brecha crece.
  5. **Ablación de la edad** (`*birth*`; mismos hiperparámetros, semilla y protocolo):

     | | Champion | Sin edad | Coste |
     |---|---|---|---|
     | Estabilidad OOT | 0,6660 | 0,6447 | **0,021** |
     | Gini medio OOT | 0,6826 | 0,6618 | 0,021 |
     | AUC OOT | 0,8454 | 0,8347 | 0,011 |
     | Estabilidad OOF | 0,6144 | 0,5980 | 0,016 |
     | AIR < 25 | 0,73 | 0,84 | — |
     | O/E < 25 | 1,47 | 1,89 | — |
     | Impago de los aprobados < 25 | 2,6 % | 3,0 % | — |

     - **El coste es cuatro veces el umbral de 0,005** de ADR-005. En el OOT y en los folds.
     - **Sin la edad sube el AIR de los jóvenes, pero empeora su tarificación.** El O/E pasa
       de 1,47 a 1,89 y se aprueban más jóvenes que impagan. Otras variables (antigüedad
       laboral, historial de buró) actúan de proxy parcial.
     - **Decisión (2026-12-14):**
       - El champion mantiene la edad.
       - `lgbm_champion_no_age_strict` queda como challenger documentado, marcado **«pendiente
         de cumplimiento normativo»**.
       - Cumplimiento debe confirmar que el uso de la edad está justificado por el riesgo y es
         proporcionado; si no, el challenger pasa a champion con el coste medido arriba.
  6. **Estrategia de decisión** (`evaluation/strategy.py`, `strategy` en `configs/base.yaml`):
     - **Cortes:** aprobar el 80 % de menor PD y revisar el 10 % siguiente. Se fijan en la
       ventana de calibración y se aplican al OOT sin reajustar, como en producción.
     - **Score:** 600 puntos = odds 50:1 y 20 puntos dobla las odds. Las bandas tienen 20
       puntos (un PDO).
     - **El 80/10 es un supuesto de negocio.** Una política real lo fijaría por rentabilidad
       (pérdida esperada frente a margen) y capacidad de revisión.

     Resultado en el OOT:

     | | Aprobar | Revisar | Denegar |
     |---|---|---|---|
     | Champion (PD ≤ 3,05 % / > 5,59 %) | 78,6 %, impago 0,73 % | 10,5 %, 3,9 % | 10,9 %, 10,6 % |
     | Scorecard (PD ≤ 3,01 % / > 5,12 %) | 76,9 %, impago 0,93 % | 11,0 %, 3,9 % | 12,2 %, 8,2 % |

     - **Swap-set con los cortes de la política:** entran 11.351 solicitudes con un impago del
       1,4 % y salen 8.496 con un 4,5 %.
     - **Swap-set a igual tasa de aprobación (80 %):** 9.291 en cada sentido, con un impago
       del 1,5 % en las que entran frente al 5,1 % en las que salen.
- **Tests:**
  - `tests/test_explain.py`:
    - descripciones, con el par corregido;
    - reason codes solo con contribuciones positivas;
    - cortes, bandas y swap-set;
    - AIR y O/E por grupo.
  - `tests/test_build.py`: `test_sex_is_never_a_feature`.
  - `tests/test_train.py`:
    - `check_monotone` detecta violaciones sin restricciones y ninguna con ellas;
    - `test_monotone_method_is_not_advanced`;
    - persistencia del bundle y de las predicciones.
  - `tests/test_binning.py`: binning único para WoE y PSI (ADR-007).
- **Pendiente (semana 5):**
  - monitorización del O/E por sexo y por tramo de edad (ADR-010);
  - recalibración en ventana móvil;
  - revisión de cumplimiento sobre la edad (punto 5).

## ADR-010 · Monitorización semanal, recalibración y registro con regla de promoción
- **Fecha:** 2026-12-14 · **Estado:** aceptada.
- **Contexto:** semana 5. El champion (`lgbm_champion_strict`) está validado en el OOT 77–91.
  Faltaba cómo vigilarlo semana a semana, si conviene recalibrar en ventana móvil y cómo se
  decide sustituirlo.
- **Decisiones:**
  1. **Informe semanal en dos comandos, según la latencia de la señal:**
     - **`credit-risk drift`** usa solo variables y score, así que está disponible al día
       siguiente. Calcula:
       - el PSI del score;
       - el CSI de las 20 variables con más |SHAP| medio, con el binning único de ADR-007.
     - **`credit-risk evaluate`** necesita el impago observado, que en producción llega con
       meses de retraso. Añade al drift:
       - Gini semanal;
       - O/E global, por sexo y por tramo de edad;
       - ECE;
       - el challenger de recalibración.
     - **Salida:** `reports/monitoring/{drift,csi,weekly,groups,recalibration}_<run>.csv` y
       `summary_<run>.md`. Solo agregados, nunca filas por solicitud.
     - **Referencia:** la ventana de calibración (69–76), la primera puntuación del modelo final
       fuera de muestra. Las semanas de entrenamiento no sirven porque sus scores son
       *in-sample*.
  2. **Umbrales OK / WARNING / ALERT** (`monitoring` en `configs/base.yaml`). El estado de la
     semana es el peor de sus señales.

     | Señal | WARNING | ALERT |
     |---|---|---|
     | PSI del score y CSI por variable | ≥ 0,10 | ≥ 0,25 |
     | Gini semanal (caída frente a la referencia) | ≥ 0,05 | ≥ 0,10 |
     | O/E global | \|O/E − 1\| ≥ 0,10 y \|z\| ≥ 2 | ≥ 0,20 y \|z\| ≥ 3 |
     | O/E por grupo (sexo, edad) | ídem, sobre el **cambio** del grupo | ídem |
     | Brecha O/E hombres / mujeres | aumento con z ≥ 2 | z ≥ 3 |

     - **El O/E exige efecto y significación.** Con ~200 impagos por semana (~25 en los
       menores de 25), una desviación del 10 % puede ser ruido. z = (O − E) / √Σp(1 − p).
     - **Por grupo se vigila el cambio, no el nivel.** El criterio **se cambió tras la
       primera ejecución** (2026-12-14) y se deja constancia aquí:
       - *Primera versión:* evaluaba el O/E de cada grupo frente a 1, con los mismos umbrales
         que el global. Sobre el OOT del champion daba:
         - estado global ALERT en 13 de 15 semanas;
         - sexo en ALERT 12 semanas;
         - edad en ALERT 7 y en WARNING 5.
       - *Por qué se cambió:* casi todas esas alarmas repetían niveles ya conocidos y
         documentados (mujeres 0,72, menores de 25 1,47; ADR-009). Una alarma que suena todas
         las semanas no aporta información: no distingue «sigue igual» de «ha empeorado», y
         acaba sin leerse, que es justo el fallo que la monitorización debe evitar.
       - *Ahora:* los esperados del grupo se ajustan por su O/E de referencia y por el O/E
         global de la semana. Se alarma si el grupo se descalibra **más que la cartera**
         respecto a su nivel. Resultado: 2 OK, 11 WARNING y 2 ALERT. Las 2 ALERT son de O/E
         global (la caída del impago), y la edad y el sexo bajan a WARNING en 8 y 2 semanas.
       - *Qué no cambia:* el umbral global, que sigue frente a 1.
       - *Riesgo aceptado:* un grupo que ya empezara mal no alarma por su nivel. Por eso el
         nivel se revisa aparte (siguiente punto) y un test fija el comportamiento
         (`test_known_group_level_is_not_an_alarm_but_a_change_is`).
       - *El nivel no se pierde:* se reporta (`oe`, `oe_ref`), está en la model card y se
         revisa en el comité trimestral.
     - **La brecha por sexo se vigila como aumento** frente a la de referencia (1,6×). No se
       puede corregir con el sexo (ADR-009).
  3. **Resultado del champion en el OOT** (15 semanas): 2 OK, 11 WARNING, 2 ALERT.
     - **Drift:**
       - PSI del score ≤ 0,02 todas las semanas.
       - CSI máximo de 0,05–0,11. Lo marcan `person_1_empl_employedfrom_271D_days_max` hasta
         la semana 86 y, después, `days30_165L` (consultas al buró en 30 días, WARNING en
         89–91).
       - No hay drift de población relevante.
     - **Gini:** dentro de lo normal (una semana en WARNING: 0,61 en la 82).
     - **Calibración global:** es lo que falla. O/E en WARNING o ALERT en 7 semanas y ALERT en
       la 86 y la 88 (0,74 y 0,75): el impago sigue cayendo después de 69–76.
     - **Grupos:**
       - edad: WARNING en 8 semanas, sobre todo en 55+, que se acercan a la calibración de la
         cartera (O/E relativo 1,2–1,6);
       - sexo: WARNING en 2 semanas;
       - la brecha por sexo no crece en ninguna semana.
  4. **Challenger de recalibración en ventana móvil** (Platt con las últimas 8 semanas
     etiquetadas; `rolling_recalibration`, sin usar nunca la etiqueta de la semana
     evaluada). Mismo modelo y mismo orden de scores; solo cambia el mapeo score → PD.

     | OOT 77–91 | Fijo (69–76) | Móvil, retraso 0 | Móvil, retraso 4 semanas |
     |---|---|---|---|
     | O/E agregado | 0,881 | 0,957 | 0,901 |
     | ECE agregado | 0,0029 | 0,0015 | 0,0023 |
     | Media semanal de \|O/E − 1\| | 0,133 | 0,113 | 0,138 |
     | Semanas en que mejora el O/E del fijo | — | 10/15 | 5/15 |
     | Semanas con O/E no OK | 7 | 6 | 6 |

     - **Con la etiqueta inmediata, la ventana móvil sigue la caída del prior.** El O/E
       agregado pasa de 0,88 a 0,96.
     - **Con un retraso realista no aporta semana a semana.** Con 4 semanas mejora el O/E en
       5 de 15 semanas, y **4 semanas es optimista**:
       - en consumo, la definición habitual de impago (90 días de mora dentro de una ventana
         de desempeño) hace que la etiqueta de una cohorte tarde **meses** en madurar;
       - con ese retraso, una ventana móvil calibraría siempre con un prior aún más antiguo, y
         su ventaja se reduce todavía más.

       Esto refuerza la recalibración por evento: se dispara con la señal de O/E de las
       cohortes ya maduras y se valida antes de aplicarla, en lugar de perseguir cada semana un
       prior que no se observa a tiempo. El O/E semanal oscila
       entre 0,74 y 1,13, con impagos del 1,8 % al 2,8 % según la semana. Esa variación es en
       gran parte ruido y choques de una semana, que ninguna ventana de 8 semanas con retraso
       puede seguir.
     - **Decisión:**
       - Se mantiene el calibrador fijo.
       - **La recalibración pasa a ser por evento:** si el O/E global está en WARNING o ALERT
         4 semanas seguidas, se recalibra con las 8 últimas semanas maduras, previa
         validación.
       - En este OOT se habría disparado en la semana 88 (85–88).
       - El móvil queda como challenger en sombra.
     - **Promoción del móvil:** pasaría a política por defecto si, con el retraso real de la
       etiqueta, mejora \|O/E − 1\| en al menos el 60 % de las semanas durante 8 o más semanas
       y no empeora el ECE agregado.
  5. **Registro MLflow** (`credit-risk register`, declarativo en `configs/registry.yaml`,
     idempotente):
     - **Estructura:** un modelo registrado (`credit-risk-pd`) con una versión por run.
     - **Contenido de cada versión:** el bundle completo (modelo, calibrador, lista de
       variables y su SHA-256) como `pyfunc` que devuelve la PD calibrada. Un test comprueba
       que `models:/credit-risk-pd@champion` reproduce la PD del bundle.
     - **Los alias dicen el papel; los tags, el estado de cumplimiento:**

       | Alias | Run | Estabilidad OOT | Estado |
       |---|---|---|---|
       | `champion` | `lgbm_champion_strict` | 0,666 | edad pendiente de cumplimiento |
       | `challenger_lag_suspects` | `lgbm_tuned_strict` (236 variables) | 0,673 | bloqueado: riesgo de fuga |
       | `challenger_no_age` | `lgbm_champion_no_age_strict` | 0,645 | pendiente de cumplimiento |
       | `challenger_scorecard` | `scorecard_strict` | 0,564 | referencia interpretable |

       `challenger_lag_suspects` se reentrenó con `basic` para registrarlo (ADR-009): 0,6734,
       +0,0074 sobre el champion (+0,0078 con `advanced`).
     - **No se registran:**
       - el modelo `competition` (bloque 4), que usa información no disponible en la fecha de
         decisión;
       - el calibrador móvil, que es una política y no un modelo.
  6. **Regla de promoción** (`registry.promotion_check`, con test). Se evalúa en este orden y
     cualquier bloqueo detiene la promoción:
     1. **Puertas de gobierno, no negociables:**
        - sin atributos protegidos como variable (R0);
        - sin variables sospechosas de fuga (ADR-008);
        - 0 violaciones de monotonía en las predicciones (ADR-009);
        - cumplimiento `approved`;
        - AIR mínimo no inferior a min(0,80, el del champion).
     2. **Evidencia:**
        - estabilidad OOT ≥ la del champion + 0,005 (el mismo umbral de la ablación, del orden
          de la sd entre folds);
        - estabilidad en los folds no peor en más de 0,005;
        - ECE OOT no peor en más de 0,001.
     3. **Operativa:**
        - al menos 4 informes semanales en sombra;
        - ninguna semana en ALERT atribuible al challenger.
     4. **Aprobación y trazabilidad:**
        - firma de validación de modelos;
        - el alias `champion` se mueve a la nueva versión y la anterior pasa a
          `previous_champion`, para revertir sin reentrenar.

     Aplicada a los challengers actuales, **ninguno se promueve**:
     - `challenger_lag_suspects` gana en métrica (+0,0074), pero lo bloquean las 21
       sospechosas de fuga. Es exactamente el caso para el que existe la puerta de gobierno.
       En sombra, además, su O/E global da ALERT en 3 semanas, frente a 2 del champion.
     - `challenger_no_age` y `challenger_scorecard` no superan la puerta de evidencia (−0,021
       y −0,102), y el primero tiene además cumplimiento pendiente.
- **Limitaciones:**
  - **El OOT es retrospectivo:** el impago de todas las semanas se conoce a la vez. El
    retraso de 4 semanas del challenger es una cota optimista. El real, con impago a 90 días,
    es de meses, y depende de la definición de la competición, que no se publica. Las señales
    de O/E y Gini del informe semanal llegarían con ese mismo retraso; solo el drift es
    inmediato.
  - **Grupos pequeños:** los umbrales por grupo pierden potencia; por debajo de 10 impagos
    esperados el estado es `n/a`.
- **Tests:**
  - `tests/test_monitoring.py`:
    - el O/E exige efecto y significación;
    - la brecha por sexo es direccional;
    - un nivel de grupo conocido no alarma y un cambio sí;
    - el informe semanal detecta drift, descalibración y brecha;
    - la recalibración móvil no usa etiquetas futuras.
  - `tests/test_train.py`:
    - registro con alias e idempotencia;
    - el `pyfunc` reproduce la PD del bundle;
    - la regla de promoción aplica el gobierno antes que la métrica;
    - el modelo portable para Kaggle reproduce la PD.

## ADR-011 · Envío a Kaggle, control de entrada fail-loud y sondeo del test oculto

- **Estado:** aceptada (2026-12-14).
- **Contexto:**
  - Primeros envíos: champion 0,48007 / 0,40303 (público / privado); challenger
    `lgbm_tuned_strict` 0,48256 / 0,40806.
  - Están muy por debajo del OOT interno (0,666). El techo sin *metric hacking* ronda
    0,53 en privado (writeup del 1.er puesto), así que el hueco real que hay que explicar es
    ≈ 0,13, no 0,26.
  - Hipótesis principal: el test oculto trae algo que el test público, de 10 casos, no
    muestra, y el pipeline lo absorbe en silencio.
- **Comprobaciones sin envíos:**
  - **La submission se une por `case_id`:** id y score salen de la misma fila del mismo
    frame. Se verifica que coincide el conjunto de ids con `test_base` y que no hay
    duplicados.
  - **El cast al contrato no anula valores.** En todo train: 116 casts no triviales
    (String→Date), 0 valores no nulos convertidos en nulo y 0 decimales truncados; en test
    igual (130). El cast es estricto (`cast` sin `strict=False`, `to_date` con formato), así
    que un valor no representable hace fallar el notebook en lugar de anularse.
  - **Queda un camino silencioso:** una columna que no llega se rellena con nulos.
- **Decisión: control de entrada fail-loud** (`credit_risk.monitoring.input_checks`), que
  viaja con el modelo en `model.json`:
  - **Perfil por variable:** proporción de nulos en el OOT (77–91) y tolerancia
    `max(0,20; 1,5 × máx. desviación semanal en 60–91)`.
    - Calibrado en train: la mediana de esa desviación es 0,04 y el p99, 0,17.
    - Una variable con tendencia (`posfstqpd30lastmonth_3976962P`, 0,67) recibe más holgura.
  - **Reglas:**
    - proporción fuera de tolerancia, con ≥ 500 casos;
    - variable 100 % nula cuando en referencia era < 90 %, si es improbable por azar
      (`ref^n < 1e-6`). Con los 10 casos públicos, un 85 % de nulos daría 100 % un 20 % de las
      veces.
  - **Validación con datos reales:** no salta en ningún bloque de semanas 10–91, incluidas
    60–76, que el perfil no usa como referencia. Sí salta en 0–9 (8 y 16 variables), el
    régimen de cobertura que ya se excluye del entrenamiento.
  - **También pasa a la API** (semana 6): por petición solo aplica la regla del 100 %; la de
    proporción se aplica a los lotes.
  - El notebook lo activa por defecto (`CHECK = "raise"`). `"off"` existe solo para obtener
    una puntuación de diagnóstico.
- **Sondeo** (presupuesto: 3 envíos):

  | Envío | Modelo | Control | Resultado |
  |---|---|---|---|
  | 1 | champion `strict` | `raise` | **falla** en el test oculto |
  | 2 | `lgbm_champion_competition` | `off` | 0,50128 / 0,42314 |
  | 3 | `lgbm_champion_competition` | `raise` | **falla** en el test oculto |

  - **Envío 1:** la única diferencia con el envío que puntuó es el control, así que el test
    oculto tiene al menos una variable del modelo con nulos fuera del perfil.
  - **Envío 2:** la política de fechas vale +0,020 en privado y +0,021 en público, frente a
    +0,003 en el OOT.
  - **Envío 3:** el desajuste existe también sin la política `strict`, así que está en los
    datos crudos del test oculto y no lo crea nuestra anulación de fechas posteriores.
  - Por qué este diseño: cada fallo es un bit, porque Kaggle no muestra el log del
    reentreno. Se eligieron los bits que separan «error nuestro» de «datos distintos».
- **Consecuencias:**
  - El champion sigue siendo `strict`: +0,020 no compensa usar información que puede no
    existir en la fecha de decisión (ADR-005).
  - Las puntuaciones del leaderboard se obtienen con el control desactivado, **sabiendo** que
    la entrada está fuera de perfil. En producción, ese lote no se puntuaría: se escalaría.
  - **Issue abierta (README, Trabajo futuro), ≈ 0,09–0,11 sin explicar.** Candidatos:
    - el modelo final ve 10–66 y no se ha reentrenado con 10–91 para el envío;
    - qué variables salen del perfil (requiere más envíos de sondeo);
    - la penalización por pendiente en un test más largo.
  - **Operativa:**
    - la versión del notebook que se envía es la que se ha ejecutado con el test público;
    - tras publicar una versión del dataset, una ejecución tomó la versión anterior (falló
      en el test público y no consumió envío): el log imprime el modo y el control para
      verificarlo.
- **Tests:** `tests/test_monitoring.py`:
  - la deriva normal pasa;
  - una columna ausente o vacía falla;
  - con pocos casos no hay falso positivo;
  - el filtro por regla funciona.

  En `tests/test_train.py`, el perfil y el modo viajan con el modelo portable y una columna
  perdida falla.

## ADR-012 · API de scoring: paquete del registro, registros crudos y prueba de integración

- **Estado:** aceptada (2026-12-14).
- **Contexto:** la API debe servir el modelo del registro (alias `champion`) y devolver PD,
  score, decisión y reason codes, con la validación de entrada de `artifacts/schema.json`. La
  imagen se prueba en CI, donde no hay datos de Kaggle.
- **Decisiones:**
  1. **Entrada = registros crudos por tabla, no variables calculadas.**
     - Así `schema.json`, el contrato de las tablas crudas, valida de verdad.
     - Las variables se calculan con `cli.build_features`, el mismo código que en
       entrenamiento y en Kaggle: no hay una segunda implementación que pueda divergir.
     - Coste: ~0,5 s por solicitud, suficiente para admisión online.
     - Alternativa descartada: recibir las 209 variables. Es más rápido, pero traslada al
       cliente la lógica de agregación y la política anti-fuga, que es justo lo que no debe
       duplicarse.
  2. **Paquete de servicio exportado del registro** (`credit-risk export-serving`):
     - El alias se resuelve a una versión y se descarga el pyfunc.
     - Junto a él va el contrato: cortes de la estrategia, textos y redacción de los motivos,
       perfil de nulos y SHA del esquema.
     - La imagen no lleva el modelo: lo monta. Así no depende de la base de datos de MLflow ni
       de rutas absolutas de la máquina que entrenó.
     - `/health` expone versión y run. Promover = mover el alias y volver a exportar.
  3. **PD del pyfunc del registro, sin reimplementarla:**
     - SHAP sobre la misma matriz que da la PD (`registry.model_frame`, compartida).
     - Las versiones ya registradas llevan su clase serializada, así que la función vive en
       el módulo y no en la clase.
  4. **Fail-loud:**
     - `422 contract`: tabla o columna desconocida, tipo no convertible, `case_id`
       incoherente o columna de solo entrenamiento, con la ruta de cada error;
     - `422 input_out_of_profile`: control de entrada de ADR-011. Con un caso solo aplica la
       regla del 100 %, así que las 29 variables que nunca faltan en el OOT son
       obligatorias;
     - una fuente opcional ausente (p. ej. buró) se puntúa con normalidad.
  5. **Modelo de demostración sintético por el pipeline real** (`serving.demo`): raw
     sintético → `build_features` → `train` → `register_run` → `export_serving`. Lo usan los
     tests (`tests/test_serving.py`) y CI. No es un mock: si cambia el pipeline, la demo
     cambia con él.
  6. **Imagen:**
     - Python 3.12, la versión con la que se registró el pyfunc;
     - extra `serving` (`mlflow-skinny`, sin catboost ni optuna) con las versiones del lock
       de CI;
     - usuario sin privilegios, `HEALTHCHECK`;
     - `.dockerignore` en lista blanca: ni datos ni modelos ni credenciales.
- **Verificación:**
  - Con el champion real, el caso 57543 del test público da la misma PD, al bit
    (0,0296284858697254), que el notebook de Kaggle.
  - Tests:
    - las variables de la API son idénticas a las del dataset de entrenamiento en 5 casos;
    - la PD es la del pyfunc;
    - la carta usa la redacción neutra de la edad;
    - 7 violaciones de contrato dan 422 con su ruta;
    - sin datos obligatorios, 422; sin fuentes opcionales, 200;
    - sin modelo, 503.
  - CI: la imagen arranca `healthy` y `scripts/smoke_api.py` pasa por HTTP.
- **Hallazgo de la demo:** el test de la carta detectó que la restricción de monotonía de la
  edad del modelo sintético tenía el signo cambiado. La variable son días cumplidos
  (positiva), así que va −1; con +1 el modelo la ignoraba (ganancia 0).
