"""Agregación de tablas 1:N (depth 1 y 2) a una fila por ``case_id``.

La fuga temporal **no** se trata aquí: las tablas llegan ya filtradas por la política
anti-fuga (``data.leakage``), con las fechas convertidas a días/meses antes de la decisión.
Las ventanas temporales solo se calculan si se indica explícitamente la columna de
referencia (``window_col``, en días antes de la decisión): elegirla es una decisión de
feature engineering por tabla, no un efecto del orden de las columnas.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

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


def null_missing_codes(table: pl.LazyFrame, codes: Sequence[str]) -> pl.LazyFrame:
    """Códigos de relleno de las categóricas (``a55475b1``) → nulo: no son una categoría."""
    if not codes:
        return table
    str_cols = [c for c, t in table.collect_schema().items() if t == pl.String]
    return table.with_columns(
        pl.when(pl.col(c).is_in(list(codes))).then(None).otherwise(pl.col(c)).alias(c)
        for c in str_cols
    )


def aggregate_two_level(
    table: pl.LazyFrame,
    name: str,
    id_col: str = "case_id",
    group_col: str = "num_group1",
    time_col: str | None = None,
    flag_cols: Sequence[str] = (),
    windows: Sequence[float] = (),
) -> pl.LazyFrame:
    """Agrega una tabla depth 2 en dos niveles: registro → contrato → caso (ADR-005).

    Una sola pasada a nivel caso mezcla contratos de distinta longitud: el máximo de DPD de un
    caso con 1 contrato de 36 meses y el de otro con 6 contratos de 6 meses no miden lo mismo.
    Primero se resume cada contrato (``group_col``) y después se resumen los contratos.

    Nivel 1 (por contrato):
    - ``n``: nº de registros; numéricas: ``max`` y ``mean``; categóricas: ``nunique``.
    - ``time_col`` (antigüedad respecto a la decisión): ``min`` (registro más reciente) y
      ``max`` (profundidad del historial).
    - ``flag_cols`` (> 0 = incidencia): ``pos_share`` (cuota de registros con incidencia),
      ``last_pos`` (antigüedad de la última incidencia) y ``max_w{w}`` (máximo en los
      registros con antigüedad ≤ w).

    Nivel 2 (por caso): ``max`` y ``mean`` de cada resumen de contrato, ``{name}_n_groups``,
    ``{name}_n_records`` y ``{name}_{flag}_n_groups_pos`` (contratos con alguna incidencia).
    Todas las salidas numéricas en Float32 (memoria), salvo los recuentos.
    """
    schema = table.collect_schema()
    keys = {id_col, group_col, *GROUP_KEYS}
    bool_cols = [c for c, t in schema.items() if t == pl.Boolean]
    if bool_cols:
        table = table.with_columns(pl.col(bool_cols).cast(pl.Int8))
        schema = table.collect_schema()
    num_cols = [c for c, t in schema.items() if c not in keys and t.is_numeric() and c != time_col]
    cat_cols = [c for c, t in schema.items() if c not in keys and t == pl.String]
    missing = [c for c in (*flag_cols, *([time_col] if time_col else [])) if c not in schema]
    if missing:
        raise KeyError(f"{name}: columnas de la especificación inexistentes: {missing}")

    l1: list[pl.Expr] = [pl.len().alias("n")]
    for c in num_cols:
        l1 += [pl.col(c).max().alias(f"{c}_max"), pl.col(c).mean().alias(f"{c}_mean")]
    l1 += [pl.col(c).drop_nulls().n_unique().alias(f"{c}_nunique") for c in cat_cols]
    if time_col:
        t = pl.col(time_col)
        l1 += [t.min().alias(f"{time_col}_min"), t.max().alias(f"{time_col}_max")]
    for c in flag_cols:
        pos = pl.col(c) > 0
        l1.append(pos.cast(pl.Float64).mean().alias(f"{c}_pos_share"))
        if time_col:
            l1.append(pl.col(time_col).filter(pos).min().alias(f"{c}_last_pos"))
            for w in windows:
                recent = pl.col(time_col) <= w
                l1.append(pl.col(c).filter(recent).max().alias(f"{c}_max_w{w:g}"))
    contracts = table.group_by(id_col, group_col).agg(l1)

    feats = [f for f in contracts.collect_schema().names() if f not in (id_col, group_col, "n")]
    l2: list[pl.Expr] = [
        pl.len().alias(f"{name}_n_groups"),
        pl.col("n").sum().alias(n_records_col(name)),
        pl.col("n").cast(pl.Float32).mean().alias(f"{name}_n_mean"),
        pl.col("n").max().alias(f"{name}_n_max"),
    ]
    for f in feats:
        col = pl.col(f).cast(pl.Float32)
        l2 += [col.max().alias(f"{name}_{f}_max"), col.mean().alias(f"{name}_{f}_mean")]
    l2 += [(pl.col(f"{c}_max") > 0).sum().alias(f"{name}_{c}_n_groups_pos") for c in flag_cols]
    return contracts.group_by(id_col).agg(l2)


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


def aggregate_table(
    table: pl.LazyFrame,
    name: str,
    id_col: str = "case_id",
    two_level: Mapping[str, object] | None = None,
    missing_codes: Sequence[str] = (),
) -> pl.LazyFrame:
    """Agrega una tabla depth>0 a nivel caso: dos niveles si está en ``two_level``, uno si no.

    ``two_level``: tabla → especificación con ``group_col``, ``time_col``, ``flag_cols`` y
    ``windows`` (``config.TwoLevelSpec`` o un objeto con esos atributos). Las agregadas
    flotantes salen en Float32: la tabla de casos tiene cientos de columnas.
    """
    table = null_missing_codes(table, missing_codes)
    spec = (two_level or {}).get(name)
    if spec is None:
        out = aggregate_depth_table(table, name, id_col=id_col)
    else:
        out = aggregate_two_level(
            table,
            name,
            id_col=id_col,
            group_col=spec.group_col,
            time_col=spec.time_col,
            flag_cols=spec.flag_cols,
            windows=spec.windows,
        )
    floats = [c for c, t in out.collect_schema().items() if t == pl.Float64]
    return out.with_columns(pl.col(floats).cast(pl.Float32)) if floats else out


def count_columns(name: str, columns: Sequence[str]) -> list[str]:
    """Recuentos de una tabla agregada: nº de registros, de contratos y de contratos con
    incidencia. Son los únicos agregados con un valor natural (0) cuando no hay registros."""
    exact = {n_records_col(name), f"{name}_n_groups"}
    return [
        c for c in columns if c in exact or (c.startswith(name) and c.endswith("_n_groups_pos"))
    ]


def build_case_table(
    base: pl.LazyFrame,
    depth_tables: dict[str, pl.LazyFrame],
    id_col: str = "case_id",
    static_tables: dict[str, pl.LazyFrame] | None = None,
    two_level: Mapping[str, object] | None = None,
    missing_codes: Sequence[str] = (),
    source_ids: Mapping[str, pl.LazyFrame] | None = None,
) -> pl.LazyFrame:
    """Une la tabla base con las tablas estáticas (1:1) y las agregadas (depth 1/2).

    Recuentos de un caso sin filas en la tabla agregada:

    - **nulo** si el caso no aparece en la tabla **física** de origen: no se distingue "sin
      historial" de "la fuente no estaba disponible" (p. ej. el historial cerrado de
      credit_bureau_a_2 no existe antes de la semana 21);
    - **0** si aparece en ella pero el subconjunto queda vacío: otro tipo de registro (activos
      frente a cerrados) o filas descartadas por la política ``strict``. La fuente se consultó y
      no tiene registros de ese tipo.

    ``source_ids``: tabla (lógica) → ``case_id`` presentes en su tabla física antes de la
    política. Sin él, todos los recuentos ausentes quedan nulos. El resto de agregados
    (medias, máximos...) son siempre nulos sin registros.
    """
    df = join_static_tables(base, static_tables or {}, id_col)
    source_ids = source_ids or {}
    for name, tbl in depth_tables.items():
        agg = aggregate_table(tbl, name, id_col, two_level, missing_codes)
        df = df.join(agg, on=id_col, how="left")
        counts = count_columns(name, agg.collect_schema().names())
        if name in source_ids and counts:
            flag = f"_in_{name}"
            ids = source_ids[name].select(id_col).unique().with_columns(pl.lit(True).alias(flag))
            df = (
                df.join(ids, on=id_col, how="left")
                .with_columns(
                    pl.when(pl.col(flag)).then(pl.col(c).fill_null(0)).otherwise(pl.col(c))
                    for c in counts
                )
                .drop(flag)
            )
    return df
