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

## ADR-005 · Agregación de tablas depth 1/2 · **PENDIENTE** (se decide tras `01_eda.ipynb` §c)
- **Fecha de apertura:** 2026-12-07
- **Contexto:** `aggregate_depth_table` agrega todas las tablas directamente a `case_id` y usa
  como fecha de referencia anti-fuga la primera columna de tipo fecha (`date_cols[0]`), que
  depende del orden de columnas y no de su significado. El inventario muestra fechas centinela
  (`1900-01-01`) y tablas cuyo primer registro es posterior al inicio de `date_decision`
  (p. ej. `tax_registry_a_1` empieza el 2019-09-13).
- **Puntos a decidir:**
  1. **Depth 2 en dos niveles:** `num_group2 → num_group1 → case_id`. Agregar directamente a
     `case_id` mezcla registros de contratos distintos (p. ej. pagos de varios créditos de buró)
     y da más peso a los contratos con más filas. Agregar primero por contrato y después por
     caso conserva la estructura (p. ej. "máximo, entre contratos, de los impagos medios").
  2. **Fecha de referencia anti-fuga por tabla:** elegir de forma explícita en la
     configuración, por tabla, la columna que indica cuándo se conoció el registro (o
     declarar que la tabla no tiene ninguna), según la cuantificación de registros posteriores
     a `date_decision` del EDA.
  3. **Tratamiento de fechas centinela** (`1900-01-01`, etc.): pasarlas a nulo antes de
     calcular antigüedades y ventanas.
  4. **Columnas booleanas en tablas depth:** `aggregate_depth_table` solo agrega columnas
     numéricas y de texto; hoy se pierden 7 booleanas (`applprev_1`: 2, `person_1`: 5).
  5. **Casos sin registros en una tabla:** `<tabla>_n_records` debe valer 0 (no nulo) tras el
     *left join*.
  - Evidencia y propuesta de clasificación de fechas (`event` / `contractual` / `extraction`):
    `notebooks/01_eda.ipynb`, sección (c).
- **Ya resuelto (no forma parte de este ADR):** `num_group1`/`num_group2` excluidas como
  features (commit `fdae19d`).
