"""Estabilidad de población: PSI (score) y CSI (variables)."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index.

    Los cortes se definen por cuantiles de la distribución de referencia (``expected``).
    Regla habitual: < 0.10 estable · 0.10–0.25 vigilar · > 0.25 cambio significativo.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    e_pct = np.histogram(expected, edges)[0] / max(len(expected), 1)
    a_pct = np.histogram(actual, edges)[0] / max(len(actual), 1)
    e_pct = np.clip(e_pct, EPS, None)
    a_pct = np.clip(a_pct, EPS, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_by_period(
    df: pd.DataFrame, col: str, period_col: str, reference_periods: list, n_bins: int = 10
) -> pd.Series:
    """PSI de ``col`` en cada periodo frente a la ventana de referencia."""
    ref = df.loc[df[period_col].isin(reference_periods), col].to_numpy()
    return (
        df.groupby(period_col)[col]
        .apply(lambda s: psi(ref, s.to_numpy(), n_bins=n_bins))
        .rename(f"psi_{col}")
    )


def csi_table(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], n_bins: int = 10
) -> pd.DataFrame:
    """Characteristic Stability Index de cada variable numérica, ordenado de mayor a menor."""
    rows = [
        {"feature": c, "csi": psi(reference[c].to_numpy(), current[c].to_numpy(), n_bins)}
        for c in columns
    ]
    return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)
