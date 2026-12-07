"""Selección y limpieza de features antes del modelado."""

from __future__ import annotations

import pandas as pd

from credit_risk.evaluation.stability import psi


def drop_sparse(df: pd.DataFrame, max_missing_rate: float) -> list[str]:
    """Columnas con más de ``max_missing_rate`` de nulos."""
    miss = df.isna().mean()
    return miss[miss > max_missing_rate].index.tolist()


def drop_unstable(
    df: pd.DataFrame, cols: list[str], week_col: str, threshold: float, n_bins: int = 10
) -> list[str]:
    """Variables cuyo PSI entre la primera y la segunda mitad del periodo supera ``threshold``.

    Eliminar variables inestables suele mejorar la métrica de estabilidad aunque
    reduzca algo el Gini medio: es un *trade-off* que conviene documentar.
    """
    mid = df[week_col].median()
    early, late = df[df[week_col] <= mid], df[df[week_col] > mid]
    unstable = []
    for c in cols:
        if (
            pd.api.types.is_numeric_dtype(df[c])
            and df[c].notna().sum() > 100
            and psi(early[c].to_numpy(), late[c].to_numpy(), n_bins) > threshold
        ):
            unstable.append(c)
    return unstable


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios de negocio. Ajusta los nombres a las columnas reales tras la EDA."""
    df = df.copy()
    pairs = {
        "annuity_to_income": ("annuity_780A", "maininc_215A"),
        "credit_to_income": ("credamount_770A", "maininc_215A"),
    }
    for name, (num, den) in pairs.items():
        if num in df and den in df:
            df[name] = df[num] / df[den].replace(0, pd.NA)
    return df
