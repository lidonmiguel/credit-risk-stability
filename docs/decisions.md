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
- **Decisión:** …
- **Impacto medido:** Gini medio … → … · Estabilidad … → …

## ADR-004 · Calibración isotónica ajustada sobre OOF
- **Decisión:** calibrar con predicciones OOF, nunca con el OOT, para no contaminar la evaluación.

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
         `applprev_2`), a los meses de pago posteriores de `credit_bureau_a_2` (activos o cerrados,
         para que no entren en los recuentos) y a las filas de Hacienda posteriores a su propia
         fecha de evento (`tax_registry_b_1`: `deductiondate_4917603D`; `tax_registry_c_1`:
         `processingdate_168D`).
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
- **Trade-off strict / competition:** `competition` tendrá probablemente más Gini medio, porque ve
  impagos ocurridos después de la decisión. Pero esa ganancia no existe en producción y la cantidad
  de "futuro" varía con la semana de extracción (2–10 meses en `credit_bureau_a_2`), lo que debería
  penalizar la **estabilidad**, que es justo lo que mide la métrica. Se entrenarán los dos modos con
  la misma validación (ADR-001) y se anotarán la diferencia de Gini medio, la pendiente y la
  `gini_stability`. Que `competition` gane en el leaderboard no cambia el champion.
- **Consecuencias y riesgos:**
  - **Cambio de tasa base en el OOT:** 2,14 % frente a 3,26 % en desarrollo, tras el pico de la
    COVID. Calibrar sobre OOF sobreestimará la PD en el OOT, así que la calibración de la semana 4
    (ADR-004) deberá corregir el *prior shift* y reportar el ECE antes y después.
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
  - **Pérdida colateral en `credit_bureau_a_2`:** cada fila mezcla el pago *j* del contrato
    activo *k* con el pago *j* del contrato cerrado *k*. Al descartar las 19,1 M de filas con algún
    mes posterior (el 10,2 %) se pierden 6,07 M de meses de pago cerrados anteriores a la decisión
    (el 3,8 % de los cerrados). Alternativa para la semana 2, si la pérdida importa: separar `a_2`
    en dos tablas lógicas (activos y cerrados) y filtrar cada una por su propio mes.
  - **Pendiente para la semana 2:** agregación en dos niveles (pago → contrato → caso) y elección de
    la columna de ventana por tabla.
- **Evidencia:** `notebooks/01_eda.ipynb` §c. **Tests:** `tests/test_leakage.py`.
