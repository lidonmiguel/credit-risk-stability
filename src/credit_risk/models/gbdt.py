"""LightGBM con restricciones de monotonía y validación temporal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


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
        params["monotone_constraints_method"] = "advanced"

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
        params["monotone_constraints_method"] = "advanced"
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
