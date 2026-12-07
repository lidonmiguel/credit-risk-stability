"""Perfilado de tablas para el EDA: volumen, nulos, tipos por sufijo y fuga temporal.

Todas las funciones reciben ``LazyFrame`` y resuelven con un único ``collect`` en modo
streaming, para no materializar tablas de cientos de millones de filas.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from credit_risk.data.load import INT_COLS

# Convención de sufijos de Home Credit (feature_definitions / descripción de la competición)
SUFFIX_MEANING: dict[str, str] = {
    "P": "días de retraso (DPD)",
    "M": "categoría enmascarada",
    "A": "importe",
    "D": "fecha",
    "T": "transformación sin especificar",
    "L": "transformación sin especificar",
}
# Fechas anteriores a este umbral se consideran centinela (p. ej. 1900-01-01)
SENTINEL_BEFORE = dt.date(1901, 1, 1)
# Ventana de extracción observada: ninguna fecha de evento supera date_decision + 14 días
LAG_DAYS = 14


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


# --------------------------------------------------------------------------- base
def base_overview(
    base: pl.LazyFrame,
    week_col: str = "WEEK_NUM",
    date_col: str = "date_decision",
    target_col: str = "target",
) -> dict[str, object]:
    """Filas, rango de semanas y fechas, y tasa de impago global."""
    r = _collect(
        base.select(
            pl.len().alias("rows"),
            pl.col(week_col).min().alias("week_min"),
            pl.col(week_col).max().alias("week_max"),
            pl.col(week_col).n_unique().alias("n_weeks"),
            pl.col(date_col).min().alias("date_min"),
            pl.col(date_col).max().alias("date_max"),
            pl.col(target_col).sum().alias("defaults"),
            pl.col(target_col).mean().alias("default_rate"),
        )
    )
    return r.row(0, named=True)


def weekly_default(
    base: pl.LazyFrame,
    week_col: str = "WEEK_NUM",
    date_col: str = "date_decision",
    target_col: str = "target",
) -> pl.DataFrame:
    """Por semana: nº de casos, impagos, tasa de impago y fechas que cubre."""
    return _collect(
        base.group_by(week_col)
        .agg(
            pl.len().alias("n_cases"),
            pl.col(target_col).sum().alias("defaults"),
            pl.col(target_col).mean().alias("default_rate"),
            pl.col(date_col).min().alias("date_min"),
            pl.col(date_col).max().alias("date_max"),
        )
        .sort(week_col)
    )


# --------------------------------------------------------------------------- tablas
def table_overview(lf: pl.LazyFrame, id_col: str = "case_id") -> dict[str, float]:
    """Filas, casos únicos y filas por caso (media, mediana y máximo)."""
    per_case = lf.group_by(id_col).agg(pl.len().alias("n"))
    r = _collect(
        per_case.select(
            pl.col("n").sum().alias("rows"),
            pl.len().alias("cases"),
            pl.col("n").mean().alias("rows_per_case_mean"),
            pl.col("n").median().alias("rows_per_case_median"),
            pl.col("n").max().alias("rows_per_case_max"),
        )
    )
    return r.row(0, named=True)


def suffix_of(col: str) -> str | None:
    """Sufijo de tipo (A, D, L, M, P, T) o ``None`` para claves y columnas sin sufijo."""
    if col in INT_COLS or col == "date_decision":
        return None
    s = col[-1]
    return s if s in SUFFIX_MEANING else None


def null_rates(lf: pl.LazyFrame, top: int | None = 20) -> pl.DataFrame:
    """% de nulos por columna (de mayor a menor) con su sufijo de tipo."""
    cols = [c for c in lf.collect_schema().names() if c not in INT_COLS]
    r = _collect(lf.select([pl.len().alias("__n")] + [pl.col(c).null_count() for c in cols]))
    n = r["__n"][0]
    out = pl.DataFrame(
        {
            "column": cols,
            "null_rate": [(r[c][0] / n) if n else None for c in cols],
            "suffix": [suffix_of(c) for c in cols],
        }
    ).sort("null_rate", descending=True, nulls_last=True)
    return out.head(top) if top else out


def suffix_counts(schemas: Mapping[str, Mapping[str, pl.DataType]]) -> pl.DataFrame:
    """Matriz tabla × sufijo con el nº de columnas de cada tipo."""
    rows = []
    for table, schema in schemas.items():
        counts = {s: 0 for s in SUFFIX_MEANING}
        other = 0
        for col in schema:
            s = suffix_of(col)
            if s:
                counts[s] += 1
            elif col not in INT_COLS:
                other += 1
        rows.append({"table": table, **counts, "sin_sufijo": other, "total": len(schema)})
    return pl.DataFrame(rows)


def date_columns(schema: Mapping[str, pl.DataType], date_col: str = "date_decision") -> list[str]:
    return [c for c, d in schema.items() if d == pl.Date and c != date_col]


# --------------------------------------------------------------------------- fuga temporal
def leakage_report(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    date_cols: list[str],
    id_col: str = "case_id",
    date_col: str = "date_decision",
) -> pl.DataFrame:
    """Cuantifica, por columna de fecha, los registros posteriores a ``date_decision``.

    - ``pct_after``: % de valores no nulos con fecha > fecha de decisión.
    - ``pct_cases_after``: % de casos de la tabla con al menos un registro así.
    - ``median/max_days_after``: cuánto después (solo entre los posteriores).
    - ``pct_at_lag``: % de valores no nulos exactamente ``LAG_DAYS`` después; cerca del 100 %
      indica un desfase fijo de extracción, no un evento real.
    - ``n_sentinel``: fechas centinela (< 1901), que distorsionan antigüedades.
    """
    if not date_cols:
        return pl.DataFrame()
    j = table.select(id_col, *date_cols).join(base.select(id_col, date_col), on=id_col, how="inner")
    aggs: list[pl.Expr] = [pl.col(id_col).n_unique().alias("__cases")]
    for c in date_cols:
        after = pl.col(c) > pl.col(date_col)
        days = (pl.col(c) - pl.col(date_col)).dt.total_days()
        aggs += [
            pl.col(c).is_not_null().sum().alias(f"{c}|non_null"),
            after.sum().alias(f"{c}|n_after"),
            pl.col(id_col).filter(after).n_unique().alias(f"{c}|cases_after"),
            days.filter(after).median().alias(f"{c}|median_days_after"),
            days.filter(after).max().alias(f"{c}|max_days_after"),
            (days == LAG_DAYS).sum().alias(f"{c}|n_at_lag"),
            (pl.col(c) < SENTINEL_BEFORE).sum().alias(f"{c}|n_sentinel"),
        ]
    r = _collect(j.select(aggs)).row(0, named=True)
    cases = r["__cases"]
    rows = []
    for c in date_cols:
        nn, n_after, c_after = r[f"{c}|non_null"], r[f"{c}|n_after"], r[f"{c}|cases_after"]
        rows.append(
            {
                "column": c,
                "non_null": nn,
                "n_after": n_after,
                "pct_after": n_after / nn if nn else None,
                "pct_cases_after": c_after / cases if cases else None,
                "median_days_after": r[f"{c}|median_days_after"],
                "max_days_after": r[f"{c}|max_days_after"],
                "pct_at_lag": r[f"{c}|n_at_lag"] / nn if nn else None,
                "n_sentinel": r[f"{c}|n_sentinel"],
            }
        )
    return pl.DataFrame(rows).sort("pct_after", descending=True, nulls_last=True)


def event_date_risk(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    date_col_event: str,
    id_col: str = "case_id",
    date_col: str = "date_decision",
    target_col: str = "target",
    lag_days: int = LAG_DAYS,
) -> pl.DataFrame:
    """¿Fuga o recencia? Tasa de impago según cuándo cae el evento más reciente del caso.

    Si los casos con el evento *después* de la decisión tienen la misma tasa que los que
    lo tienen *justo antes* (misma ventana de ``lag_days``), la diferencia con el resto
    se explica por recencia (un impago reciente es más arriesgado), no por información
    del futuro. Si la tasa "después" es claramente mayor, hay fuga explotable.
    """
    days = (pl.col(date_col_event) - pl.col(date_col)).dt.total_days()
    per_case = (
        table.select(id_col, date_col_event)
        .drop_nulls(date_col_event)
        .join(base.select(id_col, date_col, target_col), on=id_col, how="inner")
        .group_by(id_col)
        .agg(days.max().alias("days"), pl.col(target_col).first())
    )
    bucket = (
        pl.when(pl.col("days") > 0)
        .then(pl.lit(f"1..{lag_days} días después"))
        .when(pl.col("days") >= -lag_days)
        .then(pl.lit(f"0..{lag_days} días antes"))
        .when(pl.col("days") >= -60)
        .then(pl.lit(f"{lag_days + 1}..60 días antes"))
        .otherwise(pl.lit(">60 días antes"))
    )
    order = pl.when(pl.col("days") > 0).then(0).when(pl.col("days") >= -lag_days).then(1)
    order = order.when(pl.col("days") >= -60).then(2).otherwise(3)
    return _collect(
        per_case.with_columns(bucket.alias("bucket"), order.alias("_o"))
        .group_by("bucket", "_o")
        .agg(pl.len().alias("n_cases"), pl.col(target_col).mean().alias("default_rate"))
        .sort("_o")
        .drop("_o")
        .with_columns(pl.lit(date_col_event).alias("column"))
    )


def load_feature_definitions(path: str | Path) -> pl.DataFrame:
    """Diccionario oficial de variables (``feature_definitions.csv``): Variable, Description."""
    return pl.read_csv(path)
