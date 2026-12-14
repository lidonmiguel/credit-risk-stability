"""LightGBM con restricciones de monotonía y validación temporal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# "basic": con NaN en el entrenamiento, "intermediate" y "advanced" violan las restricciones
# (bug conocido de LightGBM: issues #5358 y #6155, PR #7565 sin publicar; reproducción en
# scripts/repro_lgbm_monotone.py). En el champion, "advanced" violaba 102 de 114 restricciones
# e "intermediate", 6; "basic" cuesta 0 de AUC OOT (ADR-009). Lo vigila check_monotone en el
# notebook 05. Revisar cuando LightGBM publique la corrección.
MONOTONE_METHOD = "basic"


def monotone_vector(features: list[str], constraints: dict[str, int]) -> list[int]:
    """Traduce el diccionario de la config al vector que espera LightGBM."""
    return [int(constraints.get(f, 0)) for f in features]


def fit_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    params: dict[str, Any],
    monotone: dict[str, int] | None = None,
    early_stopping_rounds: int = 200,
):
    import lightgbm as lgb  # import perezoso: dependencia opcional [gbdt]

    params = dict(params)
    n_estimators = params.pop("n_estimators", 3000)
    if monotone:
        params["monotone_constraints"] = monotone_vector(list(X_train.columns), monotone)
        params["monotone_constraints_method"] = MONOTONE_METHOD

    model = lgb.LGBMClassifier(n_estimators=n_estimators, **params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(200),
        ],
    )
    return model


def fit_lgbm_fixed(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    monotone: dict[str, int] | None,
    n_estimators: int,
):
    """Modelo final sin conjunto de validación: nº de árboles fijado desde los folds."""
    import lightgbm as lgb

    params = dict(params)
    params.pop("n_estimators", None)
    if monotone:
        params["monotone_constraints"] = monotone_vector(list(X_train.columns), monotone)
        params["monotone_constraints_method"] = MONOTONE_METHOD
    return lgb.LGBMClassifier(n_estimators=n_estimators, **params).fit(X_train, y_train)


def feature_importance(model, kind: str = "gain") -> pd.DataFrame:
    imp = model.booster_.feature_importance(importance_type=kind)
    names = model.booster_.feature_name()
    return (
        pd.DataFrame({"feature": names, kind: imp})
        .sort_values(kind, ascending=False)
        .assign(share=lambda d: d[kind] / np.sum(d[kind]))
        .reset_index(drop=True)
    )


def ice_curves(model, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """ICE: margen (log-odds) de cada fila de ``X`` al recorrer ``feature`` por ``grid``.

    Devuelve una matriz filas × puntos del grid; su media por columnas es el PDP.
    """
    out = np.empty((len(X), len(grid)))
    Xg = X.copy()
    for j, v in enumerate(grid):
        Xg[feature] = v
        out[:, j] = model.predict(Xg, raw_score=True)
    return out


def check_monotone(
    model, X: pd.DataFrame, constraints: dict[str, int], n_grid: int = 25, tol: float = 1e-9
) -> pd.DataFrame:
    """Verifica que las predicciones respetan **cada** restricción activa.

    Para cada variable restringida, curvas ICE sobre un grid de sus cuantiles (en las filas de
    ``X``): con +1 el margen no puede bajar al subir el valor, con −1 no puede subir. Cuenta
    las filas con alguna violación mayor que ``tol``. Comprueba el modelo entrenado, no la
    configuración: si LightGBM ignorase una restricción, aquí se vería.
    """
    rows = []
    for f, sign in constraints.items():
        vals = X[f].dropna().to_numpy()
        if len(np.unique(vals)) < 2:
            rows.append({"feature": f, "constraint": sign, "n_rows": 0, "violations": 0})
            continue
        grid = np.unique(np.quantile(vals, np.linspace(0, 1, n_grid)))
        diffs = np.diff(ice_curves(model, X, f, grid), axis=1) * sign
        bad = (diffs < -tol).any(axis=1)
        rows.append(
            {
                "feature": f,
                "constraint": sign,
                "n_rows": len(X),
                "violations": int(bad.sum()),
                "worst": float(diffs.min()),
            }
        )
    return pd.DataFrame(rows)
