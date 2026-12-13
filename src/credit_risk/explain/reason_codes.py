"""SHAP y reason codes: los k motivos que más empujan una solicitud hacia el rechazo.

- **SHAP** en log-odds **sin calibrar** (el margen del GBDT): es aditivo y exacto
  (TreeSHAP nativo de LightGBM, ``pred_contrib``). La calibración Platt es monótona, así que
  no cambia el orden de los motivos.
- **Reason codes:** solo contribuciones que **aumentan** el riesgo (SHAP > 0). Una variable
  que reduce el riesgo nunca es motivo de denegación; si una solicitud tiene menos de ``k``
  contribuciones positivas, los huecos quedan vacíos en vez de rellenarse con motivos falsos.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def shap_contributions(model, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Contribuciones SHAP (log-odds) por solicitud y variable, y el valor base por fila.

    Para un ``LGBMClassifier``: suma de contribuciones + base = margen bruto del modelo.
    """
    raw = model.booster_.predict(X, pred_contrib=True) if hasattr(model, "booster_") else None
    if raw is None:  # otros modelos de árboles: librería shap (dependencia opcional)
        import shap

        sv = shap.TreeExplainer(model).shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        return pd.DataFrame(sv, columns=X.columns, index=X.index), np.zeros(len(X))
    return pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index), raw[:, -1]


def global_importance(contrib: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """Importancia global: media de |SHAP|, y media del SHAP con signo (dirección media)."""
    out = pd.DataFrame(
        {"mean_abs_shap": contrib.abs().mean(), "mean_shap": contrib.mean()}
    ).sort_values("mean_abs_shap", ascending=False)
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out.head(top).rename_axis("feature").reset_index()


def top_reasons(
    contrib: pd.DataFrame, k: int = 4, text: Callable[[str], str] | None = None
) -> pd.DataFrame:
    """``reason_1..k``: variables con mayor contribución **positiva** al riesgo, traducidas.

    ``attrs["features"]`` y ``attrs["contributions"]`` guardan el nombre técnico y el SHAP de
    cada motivo (trazabilidad del texto al modelo).
    """
    values = contrib.to_numpy()
    order = np.argsort(-values, axis=1)[:, :k]
    cols = np.array(contrib.columns)
    rows = np.arange(len(values))
    out, feats, vals = {}, {}, {}
    for j in range(k):
        names, v = cols[order[:, j]], values[rows, order[:, j]]
        pos = v > 0
        label = [(text(n) if text else n) if p else None for n, p in zip(names, pos, strict=True)]
        out[f"reason_{j + 1}"] = label
        feats[f"reason_{j + 1}"] = np.where(pos, names, None)
        vals[f"reason_{j + 1}"] = np.where(pos, v, np.nan)
    res = pd.DataFrame(out, index=contrib.index)
    res.attrs["features"] = pd.DataFrame(feats, index=contrib.index)
    res.attrs["contributions"] = pd.DataFrame(vals, index=contrib.index)
    return res
