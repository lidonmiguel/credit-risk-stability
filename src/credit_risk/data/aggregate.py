"""Agregación de tablas 1:N (depth 1 y 2) a una fila por ``case_id``.

Reglas clave para evitar fuga temporal:
- Solo se usan registros con fecha anterior a ``date_decision``.
- Las ventanas (últimos 3/6/12 meses) se calculan respecto a ``date_decision``.
"""

from __future__ import annotations

import polars as pl

NUM_AGGS = ("mean", "max", "min", "std", "sum")


def _numeric_aggs(cols: list[str], prefix: str) -> list[pl.Expr]:
    exprs: list[pl.Expr] = []
    for c in cols:
        for agg in NUM_AGGS:
            exprs.append(getattr(pl.col(c), agg)().alias(f"{prefix}_{c}_{agg}"))
    return exprs


def _categorical_aggs(cols: list[str], prefix: str) -> list[pl.Expr]:
    exprs: list[pl.Expr] = []
    for c in cols:
        exprs.append(pl.col(c).n_unique().alias(f"{prefix}_{c}_nunique"))
        exprs.append(pl.col(c).drop_nulls().last().alias(f"{prefix}_{c}_last"))
    return exprs


def aggregate_depth_table(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    name: str,
    id_col: str = "case_id",
    date_col: str = "date_decision",
    windows_months: tuple[int, ...] = (6, 12),
) -> pl.LazyFrame:
    """Agrega una tabla depth>0 a nivel ``case_id`` con agregados globales y por ventana."""
    schema = table.collect_schema()
    num_cols = [
        c for c, t in schema.items() if c != id_col and t.is_numeric() and c != "num_group1"
    ]
    cat_cols = [c for c, t in schema.items() if c != id_col and t == pl.Utf8]
    date_cols = [c for c, t in schema.items() if t == pl.Date]

    joined = table.join(base.select(id_col, date_col), on=id_col, how="inner")

    # Filtro anti-fuga: descartar registros posteriores a la decisión
    if date_cols:
        ref = date_cols[0]
        joined = joined.filter(pl.col(ref).is_null() | (pl.col(ref) <= pl.col(date_col)))

    out = joined.group_by(id_col).agg(
        [pl.len().alias(f"{name}_n_records")]
        + _numeric_aggs(num_cols, name)
        + _categorical_aggs(cat_cols, name)
    )

    if date_cols:
        ref = date_cols[0]
        for m in windows_months:
            w = (
                joined.filter(pl.col(ref) >= pl.col(date_col).dt.offset_by(f"-{m}mo"))
                .group_by(id_col)
                .agg(
                    [pl.len().alias(f"{name}_n_last{m}m")]
                    + [pl.col(c).mean().alias(f"{name}_{c}_mean_last{m}m") for c in num_cols]
                )
            )
            out = out.join(w, on=id_col, how="left")
    return out


def build_case_table(
    base: pl.LazyFrame,
    depth_tables: dict[str, pl.LazyFrame],
    id_col: str = "case_id",
) -> pl.LazyFrame:
    """Une la tabla base con todas las tablas agregadas."""
    df = base
    for name, tbl in depth_tables.items():
        df = df.join(aggregate_depth_table(tbl, base, name, id_col=id_col), on=id_col, how="left")
    return df
