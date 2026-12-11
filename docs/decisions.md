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
- **Calibración en el OOT:** el ECE baja de 0,0092 a 0,0044, pero el O/E queda en 0,84: el impago
  sigue bajando después de la ventana de calibración (O/E 1,00 en 69–76). Hay que monitorizarlo
  y recalibrar periódicamente (semana 5).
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
     - **Bloque 4 (`strict` frente a `competition`):** no se ejecuta en esta ronda. Es solo de
       referencia y exige reconstruir el dataset en modo `competition`.
  4. **Champion y challenger** (aplicando la regla, sin reinterpretarla):
     - **Champion:** `lgbm_tuned`, `strict`, 209 variables (sin las 21 sospechosas ni
       `*_4187*`), desde la semana 10, con 115 restricciones de monotonía activas.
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
  | AUC | 0,798 | 0,849 | 0,850 | 0,846 |
  | Gini medio | 0,586 | 0,690 | 0,691 | 0,683 |
  | Pendiente | +0,0040 | +0,0022 | +0,0024 | +0,0027 |
  | Estabilidad | 0,568 | 0,673 | 0,673 | **0,666** |
  | ECE | 0,0044 (0,0092) | 0,0033 (0,0094) | 0,0034 (0,0097) | 0,0031 (0,0098) |
  | O/E | 0,84 (0,70) | 0,87 (0,69) | 0,86 (0,69) | 0,87 (0,69) |
  | AUC OOF (sd folds) | 0,768 (0,013) | 0,823 (0,009) | 0,823 (0,009) | 0,819 (0,008) |
  | Estabilidad OOF | 0,508 | 0,621 | 0,622 | 0,615 |

  - **El champion GBDT supera a la scorecard en 0,098 de estabilidad OOT.** La ventaja viene
    del Gini (+0,10), no de una pendiente mejor: ambas pendientes son positivas, porque el
    post-COVID es más fácil de discriminar (ADR-007).
  - **Calibración:** igual que en la scorecard. El O/E queda en 0,87 tras recalibrar, porque el
    impago sigue cayendo después de 69–76. Esto confirma el challenger de recalibración en
    ventana móvil de la semana 5.
- **Pendiente:**
  - Ablación de la edad dentro del análisis de equidad (semana 4).
  - Recalibración en ventana móvil (semana 5).
  - Bloque 4, `strict` frente a `competition`, como referencia.
- **Tests:**
  - `tests/test_monotone.py`: direcciones solo para tendencias claras y estables, U, cambio de
    signo, binarias y vector alineado en el artefacto.
  - `tests/test_train.py`:
    - LightGBM de extremo a extremo con `auto` y booleanas con nulos;
    - monotonía de la predicción;
    - tuning con trials anidados en MLflow y el límite de 50;
    - regla de ablación y resolución de `@lag_suspects`.
