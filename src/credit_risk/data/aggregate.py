"""Agregación de tablas 1:N (depth 1 y 2) a una fila por ``case_id``.

La fuga temporal **no** se trata aquí: las tablas llegan ya filtradas por la política
anti-fuga (``data.leakage``), con las fechas convertidas a días/meses antes de la decisión.
Las ventanas temporales solo se calculan si se indica explícitamente la columna de
referencia (``window_col``, en días antes de la decisión): elegirla es una decisión de
feature engineering por tabla, no un efecto del orden de las columnas.
"""

from __future__ import annotations

import polars as pl

NUM_AGGS = ("mean", "max", "min", "std", "sum")
# Índices de posición dentro del caso (depth 1/2): son claves, no variables
GROUP_KEYS = ("num_group1", "num_group2")
DAYS_PER_MONTH = 30.44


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


def n_records_col(name: str) -> str:
    return f"{name}_n_records"


def aggregate_depth_table(
    table: pl.LazyFrame,
    name: str,
    id_col: str = "case_id",
    window_col: str | None = None,
    windows_months: tuple[int, ...] = (6, 12),
) -> pl.LazyFrame:
    """Agrega una tabla depth>0 a nivel ``case_id``.

    Numéricas y booleanas (como 0/1): mean/max/min/std/sum. Texto: nº de valores distintos y
    último valor. Con ``window_col``: nº de registros y medias en los últimos N meses.
    """
    schema = table.collect_schema()
    bool_cols = [c for c, t in schema.items() if t == pl.Boolean]
    if bool_cols:
        table = table.with_columns(pl.col(bool_cols).cast(pl.Int8))
        schema = table.collect_schema()
    num_cols = [
        c for c, t in schema.items() if c != id_col and t.is_numeric() and c not in GROUP_KEYS
    ]
    cat_cols = [c for c, t in schema.items() if c != id_col and t == pl.String]

    out = table.group_by(id_col).agg(
        [pl.len().alias(n_records_col(name))]
        + _numeric_aggs(num_cols, name)
        + _categorical_aggs(cat_cols, name)
    )
    if window_col is not None:
        for m in windows_months:
            w = (
                table.filter(pl.col(window_col) <= m * DAYS_PER_MONTH)
                .group_by(id_col)
                .agg(
                    [pl.len().alias(f"{name}_n_last{m}m")]
                    + [pl.col(c).mean().alias(f"{name}_{c}_mean_last{m}m") for c in num_cols]
                )
            )
            out = out.join(w, on=id_col, how="left").with_columns(
                pl.col(f"{name}_n_last{m}m").fill_null(0)
            )
    return out


def select_aggregates(
    table: pl.LazyFrame,
    name: str,
    aggs: dict[str, list[str]],
    id_col: str = "case_id",
) -> pl.LazyFrame:
    """Agregados concretos a nivel caso (``{name}_{col}_{agg}``) más ``{name}_n_records``.

    Para análisis dirigidos (p. ej. variables de control en 02_temporal_drift) sin agregar
    la tabla entera. ``aggs``: columna → lista de agregaciones de Polars (``max``,
    ``mean``, ``count``…).
    """
    return table.group_by(id_col).agg(
        pl.len().alias(n_records_col(name)),
        *(getattr(pl.col(c), a)().alias(f"{name}_{c}_{a}") for c, lst in aggs.items() for a in lst),
    )


def presence_flag(name: str) -> str:
    """Nombre del indicador de presencia de una tabla estática: static_cb_0 → has_static_cb."""
    return f"has_{name.removesuffix('_0')}"


def join_static_tables(
    df: pl.LazyFrame, static_tables: dict[str, pl.LazyFrame], id_col: str = "case_id"
) -> pl.LazyFrame:
    """Une tablas depth 0 (una fila por caso) y añade ``has_<tabla>`` = 1/0.

    La ausencia de fila no es un nulo cualquiera: en ``static_cb_0`` identifica a los
    solicitantes sin información de buró (*thin file*), una señal de riesgo en sí misma.
    """
    for name, tbl in static_tables.items():
        flag = presence_flag(name)
        df = df.join(
            tbl.with_columns(pl.lit(1, dtype=pl.Int8).alias(flag)),
            on=id_col,
            how="left",
            validate="1:1",  # depth 0 debe tener un único registro por caso
        ).with_columns(pl.col(flag).fill_null(0))
    return df


def build_case_table(
    base: pl.LazyFrame,
    depth_tables: dict[str, pl.LazyFrame],
    id_col: str = "case_id",
    static_tables: dict[str, pl.LazyFrame] | None = None,
) -> pl.LazyFrame:
    """Une la tabla base con las tablas estáticas (1:1) y las agregadas (depth 1/2)."""
    df = join_static_tables(base, static_tables or {}, id_col)
    for name, tbl in depth_tables.items():
        df = df.join(aggregate_depth_table(tbl, name, id_col=id_col), on=id_col, how="left")
        # Sin registros en esta fuente es información ("sin historial"), no un nulo
        df = df.with_columns(pl.col(n_records_col(name)).fill_null(0))
    return df
