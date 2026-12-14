# Borrador: comentario para lightgbm-org/LightGBM PR #7565

> Estado: **borrador sin publicar**. Se publicará cuando este repositorio sea público, para que
> el enlace al script funcione. Contexto: ADR-009 (`docs/decisions.md`).
> Relacionado: issues #5358 y #6155.

---

Independent confirmation on 4.7.0 from a credit-risk model (1.1M rows, 209 features,
114 monotone constraints, NaNs in many features):

- With `monotone_constraints_method="advanced"`, ICE curves violated 102/114 constraints
  (max step −0.042 in raw score; tolerance 1e-9).
- `intermediate` violated 6 (max −0.006).
- `basic` violated none.

Imputing the NaNs removed all violations. Disabling L1/L2, bagging or `feature_fraction` did
not.

**Minimal repro:**

- Setup: two Gaussian features, `monotone_constraints=[1, 0]`, 30 % NaN only in the
  unconstrained `x1`, 20 trees, 10 seeds, 400 probe rows, 30-point grid on `x0`.
- Results, as rows with a violation:

  | NaN in x1 | method | rows with x1 NaN | rows without NaN | worst step |
  |---|---|---|---|---|
  | no | any | – | 0 / 4000 | 0 |
  | yes | advanced | 115 / 1202 | 1785 / 2798 | −0.25 |
  | yes | intermediate | 110 / 1202 | 0 / 2798 | −0.011 |
  | yes | basic | 0 / 1202 | 0 / 2798 | 0 |

`advanced` fails on any row. `intermediate` fails only on rows that follow the missing-value
branch of a split on another feature. This matches the routing issue described in this PR.

Script (numpy, pandas, lightgbm only):
https://github.com/lidonmiguel/credit-risk-stability/blob/main/scripts/repro_lgbm_monotone.py
