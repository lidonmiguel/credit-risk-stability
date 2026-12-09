"""Selección y limpieza de features antes del modelado."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from credit_risk.config import DataCfg, LeakageCfg
from credit_risk.evaluation.stability import psi

# Identificadores y marcas de tiempo absolutas: nunca son features (ADR-005, punto i).
# WEEK_NUM/MONTH codifican el calendario de la muestra; en producción el modelo vería
# valores fuera del rango de entrenamiento y aprendería la deriva, no el riesgo.
NON_FEATURE_COLS = ("MONTH",)


class ForbiddenFeatureError(ValueError):
    """Una columna que no puede llegar al modelo ha sobrevivido al pipeline."""


def _is_date_like(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if s.dtype == object:
        first = s.dropna().head(1)
        return not first.empty and isinstance(first.iloc[0], dt.date)
    return False


def select_model_features(df: pd.DataFrame, data: DataCfg, leakage: LeakageCfg) -> list[str]:
    """Columnas candidatas a feature, con un guard contra tiempo absoluto.

    Excluye id, target, semana, mes y fecha de decisión. Falla (en vez de excluir en
    silencio) si queda alguna fecha o algún año/mes en crudo: eso indica que la política
    anti-fuga no se ha aplicado y el resto del dataset tampoco es de fiar.
    """
    excluded = {data.id_col, data.target_col, data.week_col, data.date_col, *NON_FEATURE_COLS}
    feats = [c for c in df.columns if c not in excluded]
    raw_ym = {c for pairs in leakage.year_month_dates.values() for p in pairs for c in p}
    bad = [c for c in feats if c in raw_ym or _is_date_like(df[c])]
    if bad:
        raise ForbiddenFeatureError(f"Fechas absolutas o años/meses en crudo como feature: {bad}")
    return feats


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
