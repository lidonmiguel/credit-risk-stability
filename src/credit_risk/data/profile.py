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
from credit_risk.evaluation.metrics import wilson_interval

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


def _timing_bucket(days: pl.Expr, lag_days: int) -> tuple[pl.Expr, pl.Expr]:
    """Etiqueta y orden del momento del evento respecto a la decisión."""
    label = (
        pl.when(days > 0)
        .then(pl.lit(f"1..{lag_days} días después"))
        .when(days >= -lag_days)
        .then(pl.lit(f"0..{lag_days} días antes"))
        .when(days >= -60)
        .then(pl.lit(f"{lag_days + 1}..60 días antes"))
        .otherwise(pl.lit(">60 días antes"))
    )
    order = pl.when(days > 0).then(0).when(days >= -lag_days).then(1)
    order = order.when(days >= -60).then(2).otherwise(3)
    return label, order


def with_wilson(df: pl.DataFrame, k_col: str = "defaults", n_col: str = "n_cases") -> pl.DataFrame:
    """Añade ``default_rate`` y su intervalo de Wilson al 95 % (``ci_low``, ``ci_high``)."""
    lo, hi = wilson_interval(df[k_col].to_numpy(), df[n_col].to_numpy())
    return df.with_columns(
        (pl.col(k_col) / pl.col(n_col)).alias("default_rate"),
        pl.Series("ci_low", lo),
        pl.Series("ci_high", hi),
    )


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
    Devuelve n, impagos, tasa e intervalo de Wilson al 95 % por tramo.
    """
    days = (pl.col(date_col_event) - pl.col(date_col)).dt.total_days()
    per_case = (
        table.select(id_col, date_col_event)
        .drop_nulls(date_col_event)
        .join(base.select(id_col, date_col, target_col), on=id_col, how="inner")
        .group_by(id_col)
        .agg(days.max().alias("days"), pl.col(target_col).first())
    )
    label, order = _timing_bucket(pl.col("days"), lag_days)
    out = _collect(
        per_case.with_columns(label.alias("bucket"), order.alias("_o"))
        .group_by("bucket", "_o")
        .agg(pl.len().alias("n_cases"), pl.col(target_col).sum().alias("defaults"))
        .sort("_o")
        .drop("_o")
    )
    return with_wilson(out).with_columns(pl.lit(date_col_event).alias("column"))


def state_field_risk(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    trigger_col: str,
    state_cols: list[str],
    id_col: str = "case_id",
    date_col: str = "date_decision",
    target_col: str = "target",
    lag_days: int = LAG_DAYS,
) -> pl.DataFrame:
    """Test de recencia sobre los campos de *estado* (importes vencidos, DPD…).

    Para cada caso se toma la fila con la fecha de impago (``trigger_col``) más reciente y
    se clasifica según cuándo cae respecto a la decisión. Para cada campo de estado se
    compara la tasa de impago de los casos con estado > 0 ("en mora") entre tramos.
    Si "después" supera a "justo antes" con intervalos de Wilson que no se solapan, los
    campos de estado de esas filas también contienen información posterior a la decisión.
    """
    days = (pl.col(trigger_col) - pl.col(date_col)).dt.total_days()
    per_case = _collect(
        table.select(id_col, trigger_col, *state_cols)
        .drop_nulls(trigger_col)
        .join(base.select(id_col, date_col, target_col), on=id_col, how="inner")
        .with_columns(days.alias("days"))
        .group_by(id_col)
        .agg(pl.exclude(id_col).sort_by("days").last())
    )
    label, order = _timing_bucket(pl.col("days"), lag_days)
    per_case = per_case.with_columns(label.alias("bucket"), order.alias("_o"))
    parts = []
    for c in state_cols:
        parts.append(
            per_case.filter(pl.col(c) > 0)
            .group_by("bucket", "_o")
            .agg(
                pl.len().alias("n_cases"),
                pl.col(target_col).sum().alias("defaults"),
                pl.col(c).median().alias("median_value"),
            )
            .with_columns(pl.lit(c).alias("column"))
        )
    out = pl.concat(parts).sort("column", "_o").drop("_o")
    return with_wilson(out)


def _ym(year: str, month: str) -> pl.Expr:
    return pl.col(year) * 12 + pl.col(month)


def _decision_ym(date_col: str) -> pl.Expr:
    return pl.col(date_col).dt.year() * 12 + pl.col(date_col).dt.month()


def year_month_pairing(table: pl.LazyFrame, pairs: list[tuple[str, str]]) -> pl.DataFrame:
    """Comprueba que cada año va con su mes: en un par bien formado, año y mes se informan
    siempre juntos (``n_both == n_year == n_month``). Detecta pares cruzados del diccionario."""
    exprs = []
    for i, (y, m) in enumerate(pairs):
        exprs += [
            pl.col(y).is_not_null().sum().alias(f"{i}|y"),
            pl.col(m).is_not_null().sum().alias(f"{i}|m"),
            (pl.col(y).is_not_null() & pl.col(m).is_not_null()).sum().alias(f"{i}|b"),
        ]
    r = _collect(table.select(exprs)).row(0, named=True)
    return pl.DataFrame(
        [
            {
                "year_col": y,
                "month_col": m,
                "n_year": r[f"{i}|y"],
                "n_month": r[f"{i}|m"],
                "n_both": r[f"{i}|b"],
                "consistent": r[f"{i}|y"] == r[f"{i}|m"] == r[f"{i}|b"],
            }
            for i, (y, m) in enumerate(pairs)
        ]
    )


def year_month_report(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    pairs: list[tuple[str, str]],
    id_col: str = "case_id",
    date_col: str = "date_decision",
    sentinel_year: int = SENTINEL_BEFORE.year,
) -> pl.DataFrame:
    """Fechas camufladas como par año/mes (columnas ``*T``): % de filas posteriores a la
    decisión (por mes), cuántos meses como máximo y años centinela."""
    lf = table.join(base.select(id_col, date_col), on=id_col, how="inner")
    exprs = []
    for i, (y, m) in enumerate(pairs):
        diff = _ym(y, m) - _decision_ym(date_col)
        exprs += [
            _ym(y, m).is_not_null().sum().alias(f"{i}|nn"),
            (diff > 0).sum().alias(f"{i}|after"),
            diff.max().alias(f"{i}|max_after"),
            (pl.col(y) < sentinel_year).sum().alias(f"{i}|sentinel"),
            pl.col(y).max().alias(f"{i}|max_year"),
        ]
    r = _collect(lf.select(exprs)).row(0, named=True)
    rows = []
    for i, (y, m) in enumerate(pairs):
        nn = r[f"{i}|nn"]
        rows.append(
            {
                "year_col": y,
                "month_col": m,
                "non_null": nn,
                "pct_after": r[f"{i}|after"] / nn if nn else None,
                "max_months_after": r[f"{i}|max_after"],
                "max_year": r[f"{i}|max_year"],
                "n_sentinel": r[f"{i}|sentinel"],
            }
        )
    return pl.DataFrame(rows)


def ym_state_risk(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    year: str,
    month: str,
    state_col: str,
    id_col: str = "case_id",
    date_col: str = "date_decision",
    target_col: str = "target",
) -> pl.DataFrame:
    """¿Contienen fuga los registros mensuales posteriores a la decisión?

    Clasifica cada caso en 2×2 según tenga ``state_col`` > 0 (p. ej. DPD) en algún mes
    **anterior o igual** al de la decisión y en algún mes **posterior**. Si, a igual estado
    previo, el estado posterior sube la tasa de impago, esos registros ven el futuro.
    """
    after = _ym(year, month) > _decision_ym(date_col)
    bad = pl.col(state_col) > 0
    per_case = (
        table.select(id_col, year, month, state_col)
        .drop_nulls([year, month])
        .join(base.select(id_col, date_col, target_col), on=id_col, how="inner")
        .group_by(id_col)
        .agg(
            (bad & ~after).any().alias("state_before"),
            (bad & after).any().alias("state_after"),
            after.any().alias("has_months_after"),
            pl.col(target_col).first(),
        )
    )
    out = _collect(
        per_case.group_by("state_before", "state_after")
        .agg(
            pl.len().alias("n_cases"),
            pl.col(target_col).sum().alias("defaults"),
            pl.col("has_months_after").sum().alias("n_with_months_after"),
        )
        .sort("state_after", "state_before")
    )
    return with_wilson(out).with_columns(pl.lit(state_col).alias("column"))


def ym_months_after_by_week(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    year: str,
    month: str,
    id_col: str = "case_id",
    date_col: str = "date_decision",
    week_col: str = "WEEK_NUM",
    bucket_weeks: int = 10,
) -> pl.DataFrame:
    """Meses de historial posteriores a la decisión, por cohorte de semanas.

    Si la tabla se cortara en la decisión (+ desfase fijo), el máximo sería ~0–1 meses en
    todas las cohortes. Si depende de la semana, el corte es una fecha de extracción por
    lotes: fuga y, además, un artefacto de calendario que rompe la estabilidad temporal.
    """
    diff = _ym(year, month) - _decision_ym(date_col)
    per_case = (
        table.select(id_col, year, month)
        .drop_nulls([year, month])
        .join(base.select(id_col, date_col, week_col), on=id_col, how="inner")
        .group_by(id_col)
        .agg(diff.max().alias("max_months_after"), pl.col(week_col).first())
    )
    return _collect(
        per_case.group_by((pl.col(week_col) // bucket_weeks * bucket_weeks).alias("week_from"))
        .agg(
            pl.len().alias("n_cases"),
            (pl.col("max_months_after") > 0).mean().alias("pct_cases_after"),
            pl.col("max_months_after").clip(lower_bound=0).mean().alias("mean_months_after"),
            pl.col("max_months_after").max().alias("max_months_after"),
        )
        .sort("week_from")
    )


def policy_impact(raw: pl.LazyFrame, clean: pl.LazyFrame) -> pl.DataFrame:
    """Filas y valores no nulos antes/después de la política anti-fuga, por columna.

    Las fechas se comparan con su versión relativa (``<col>_days``) y los años con
    ``<año>_months``; los sellos de extracción desaparecen (``non_null_clean`` nulo).
    """
    raw_cols = raw.collect_schema().names()
    clean_cols = set(clean.collect_schema().names())

    def target(c: str) -> str | None:
        for cand in (c, f"{c}_days", f"{c}_months"):
            if cand in clean_cols:
                return cand
        return None

    mapping = {c: target(c) for c in raw_cols}
    r = _collect(raw.select(pl.len().alias("__rows"), *(pl.col(c).count() for c in raw_cols)))
    kept = [t for t in mapping.values() if t is not None]
    k = _collect(clean.select(pl.len().alias("__rows"), *(pl.col(t).count() for t in kept)))
    rows = [{"column": "__rows", "non_null_raw": r["__rows"][0], "non_null_clean": k["__rows"][0]}]
    for c, t in mapping.items():
        rows.append(
            {
                "column": c,
                "non_null_raw": r[c][0],
                "non_null_clean": k[t][0] if t is not None else None,
            }
        )
    return pl.DataFrame(rows).with_columns(
        (pl.col("non_null_raw") - pl.col("non_null_clean")).alias("n_removed"),
        (1 - pl.col("non_null_clean") / pl.col("non_null_raw")).alias("pct_removed"),
    )


# --------------------------------------------------------------------------- señal univariante
QUARTILE_LABELS = ("Q1", "Q2", "Q3", "Q4")


def quartile_default_spread(
    table: pl.LazyFrame,
    base: pl.LazyFrame,
    id_col: str = "case_id",
    target_col: str = "target",
    min_unique: int = 5,
    min_bin_share: float = 0.01,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Tasa de impago por cuartil de cada variable numérica y diferencia máxima entre cuartiles.

    ``base`` debe traer ``id_col`` y ``target_col`` ya filtrada al periodo de análisis. Los
    cortes se calculan sobre los casos con valor; los nulos forman su propio tramo (en
    crédito, que falte un dato suele ser señal). Con muchos empates (variables infladas en
    cero) un cuartil puede quedar vacío: solo cuentan los tramos con ≥ ``min_bin_share`` de
    los casos. Devuelve (resumen por variable, detalle por tramo con Wilson).
    """
    lf = table.join(base.select(id_col, target_col), on=id_col, how="inner")
    schema = lf.collect_schema()
    cols = [
        c
        for c, d in schema.items()
        if c not in (id_col, target_col) and (d.is_numeric() or d == pl.Boolean)
    ]
    lf = lf.with_columns(pl.col(c).cast(pl.Float64) for c in cols)
    stats = _collect(
        lf.select(
            pl.len().alias("__n"),
            *(pl.col(c).quantile(q).alias(f"{c}|{q}") for c in cols for q in (0.25, 0.5, 0.75)),
            *(pl.col(c).n_unique().alias(f"{c}|nu") for c in cols),
        )
    ).row(0, named=True)
    n_total = stats["__n"]
    cols = [c for c in cols if stats[f"{c}|nu"] >= min_unique]
    bins = [
        sum((pl.col(c) > stats[f"{c}|{q}"]).cast(pl.Int8) for q in (0.25, 0.5, 0.75)).alias(c)
        for c in cols
    ]
    long = _collect(
        lf.select(pl.col(target_col), *bins)
        .unpivot(index=target_col, variable_name="column", value_name="bin")
        .group_by("column", "bin")
        .agg(pl.len().alias("n_cases"), pl.col(target_col).sum().alias("defaults"))
    )
    long = with_wilson(long).with_columns(
        pl.col("bin")
        .replace_strict(dict(enumerate(QUARTILE_LABELS)), default="nulo", return_dtype=pl.String)
        .alias("bucket"),
        (pl.col("n_cases") / n_total).alias("share"),
    )
    q = long.filter(pl.col("bin").is_not_null() & (pl.col("share") >= min_bin_share))
    summary = (
        q.sort("bin")
        .group_by("column")
        .agg(
            pl.len().alias("n_bins"),
            (pl.col("default_rate").max() - pl.col("default_rate").min()).alias("spread"),
            pl.col("default_rate").first().alias("rate_low"),
            pl.col("default_rate").last().alias("rate_high"),
            (
                (pl.col("default_rate").diff().drop_nulls() >= 0).all()
                | (pl.col("default_rate").diff().drop_nulls() <= 0).all()
            ).alias("monotonic"),
        )
        .filter(pl.col("n_bins") >= 2)
        .join(
            long.filter(pl.col("bin").is_null()).select(
                "column",
                pl.col("share").alias("null_share"),
                pl.col("default_rate").alias("null_rate"),
            ),
            on="column",
            how="left",
        )
        .with_columns(pl.col("null_share").fill_null(0.0))
        .sort("spread", descending=True)
    )
    return summary, long.sort("column", "bin", nulls_last=True)


def load_feature_definitions(path: str | Path) -> pl.DataFrame:
    """Diccionario oficial de variables (``feature_definitions.csv``): Variable, Description."""
    return pl.read_csv(path)
