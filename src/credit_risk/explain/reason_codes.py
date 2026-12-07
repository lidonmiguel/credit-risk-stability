"""Reason codes: los k motivos que más empujan una solicitud hacia el rechazo."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Traducción de nombres técnicos a texto comprensible para el cliente / gestor.
# Complétalo tras la EDA.
REASON_TEXT: dict[str, str] = {
    "annuity_to_income": "Cuota elevada en relación con los ingresos",
    "credit_to_income": "Importe solicitado elevado en relación con los ingresos",
}


def top_reasons(contrib: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """A partir de una matriz de contribuciones (filas = solicitudes, columnas = features),
    devuelve las ``k`` variables con mayor contribución positiva al riesgo."""
    values = contrib.to_numpy()
    order = np.argsort(-values, axis=1)[:, :k]
    cols = np.array(contrib.columns)
    out = {}
    for j in range(k):
        names = cols[order[:, j]]
        vals = values[np.arange(len(values)), order[:, j]]
        out[f"reason_{j + 1}"] = np.where(vals > 0, [REASON_TEXT.get(n, n) for n in names], None)
    return pd.DataFrame(out, index=contrib.index)


def shap_contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Contribuciones SHAP en escala log-odds para modelos de árboles."""
    import shap  # dependencia opcional [explain]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.DataFrame(sv, columns=X.columns, index=X.index)
