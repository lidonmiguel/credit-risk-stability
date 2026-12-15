# Notebooks

Los notebooks son para **explorar y comunicar**; la lógica reutilizable vive en `src/credit_risk`.
Importa siempre desde el paquete (`from credit_risk.evaluation.metrics import gini_stability`).
Los notebooks se versionan **con salidas** (`"keep_output": true` en sus metadatos, que
`nbstripout` respeta) para que se lean en GitHub sin ejecutarlos. Las salidas solo muestran
agregados y figuras: ni filas crudas, ni `case_id`, ni rutas locales. Se regeneran con
`python scripts/reproduce.py` (o `make eda` para 01–02).

| Notebook | Contenido |
|---|---|
| `01_eda.ipynb` | Estructura de las tablas depth 0/1/2, tasa de impago por semana (efecto COVID), nulos, cardinalidad |
| `02_temporal_drift.ipynb` | Deriva semanal de variables, PSI desarrollo vs. OOT, estabilidad por variable (`reports/feature_stability.csv`) |
| `05_explainability.ipynb` | SHAP global, reason codes, monotonía verificada sobre las predicciones, PDP/ICE |
| `06_fairness.ipynb` | Métricas por edad, sexo y tipo de ingresos; adverse impact ratio; ablación de la edad |
| `07_strategy.ipynb` | Cortes aprobar/revisar/denegar, bandas de score y swap-set frente a la scorecard |
