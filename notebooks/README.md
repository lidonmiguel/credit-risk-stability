# Notebooks

Los notebooks son para **explorar y comunicar**; la lógica reutilizable vive en `src/credit_risk`.
Importa siempre desde el paquete (`from credit_risk.evaluation.metrics import gini_stability`).
`nbstripout` limpia las salidas antes de cada commit.

| Notebook | Semana | Contenido |
|---|---|---|
| `01_eda.ipynb` | 1 | Estructura de tablas depth 0/1/2, tasa de impago por semana, nulos, cardinalidad |
| `02_temporal_drift.ipynb` | 1 | Evolución semanal de variables clave, PSI desarrollo vs. OOT |
| `03_scorecard_baseline.ipynb` | 2 | Tabla de IV, curvas WoE, coeficientes y Gini semanal |
| `04_lgbm_experiments.ipynb` | 3 | Comparativa de experimentos (lectura desde MLflow) |
| `05_calibration_explainability.ipynb` | 4 | Curvas de calibración, SHAP global/local, reason codes |
| `06_fairness.ipynb` | 4 | Métricas por grupo y adverse impact ratio |
| `07_monitoring.ipynb` | 5 | Dashboard de drift y simulación champion/challenger |
