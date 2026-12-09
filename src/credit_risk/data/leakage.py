"""Política anti-fuga temporal (ADR-005), aplicada a cada tabla antes de agregar.

Orden de aplicación por tabla:

1. **Higiene (ambos modos):** centinelas a nulo (con flag ``<col>_is_sentinel`` si así lo
   decidió el contrato), fechas contractuales absurdas a nulo.
2. **Solo ``strict``:** descartar filas posteriores a la decisión (y sus hijas depth 2),
   anular el estado de las filas cuyo disparador es posterior, y anular cualquier fecha de
   evento (o par año/mes) posterior a la decisión.
3. **Tiempo relativo (ambos modos):** cada fecha pasa a ``<col>_days`` (días antes de la
   decisión) y cada par año/mes a ``<año>_months`` (meses antes). Los sellos de extracción y
   las fechas absolutas desaparecen: ninguna fecha absoluta puede llegar al modelo.
"""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

from credit_risk.config import DropRowsRule, LeakageCfg

SENTINEL_SUFFIX = "_is_sentinel"


# --------------------------------------------------------------------------- utilidades
def _ym_index(year: str, month: str) -> pl.Expr:
    """Índice mensual absoluto (año·12 + mes) de un par de columnas año/mes."""
    return pl.col(year) * 12 + pl.col(month)


def _decision_month(date_col: str) -> pl.Expr:
    return pl.col(date_col).dt.year() * 12 + pl.col(date_col).dt.month()


def _null_when(cond: pl.Expr, col: str) -> pl.Expr:
    return pl.when(cond).then(None).otherwise(pl.col(col)).alias(col)


def date_roles(cols: Mapping[str, pl.DataType], policy: LeakageCfg) -> dict[str, list[str]]:
    """Clasifica las columnas Date de una tabla en extraction / contractual / event."""
    dates = [c for c, d in cols.items() if d == pl.Date]
    extraction = [c for c in dates if c in policy.extraction_dates]
    contractual = [c for c in dates if c in policy.contractual_dates]
    event = [c for c in dates if c not in extraction and c not in contractual]
    return {"extraction": extraction, "contractual": contractual, "event": event}


def validate_policy(policy: LeakageCfg, schema: Mapping[str, Mapping[str, pl.DataType]]) -> None:
    """Falla si la política cita columnas o tablas que no existen en el contrato de esquema."""
    all_cols = {c for cols in schema.values() for c in cols}
    missing = [
        c for c in [*policy.extraction_dates, *policy.contractual_dates] if c not in all_cols
    ]
    for table, pairs in policy.year_month_dates.items():
        missing += [f"{table}.{c}" for p in pairs for c in p if c not in schema.get(table, {})]
    for table, rule in policy.drop_rows_after.items():
        missing += [f"{table}.{c}" for c in rule.columns() if c not in schema.get(table, {})]
        missing += [f"tabla {t}" for t in rule.children if t not in schema]
    for table, rules in policy.null_if_after.items():
        for r in rules:
            cols = [*r.triggers, *(c for p in r.triggers_ym for c in p), *r.columns]
            missing += [f"{table}.{c}" for c in cols if c not in schema.get(table, {})]
    if missing:
        raise ValueError(f"La política anti-fuga cita columnas inexistentes: {missing}")


# --------------------------------------------------------------------------- centinelas
def sentinel_flag_columns(
    tables: Mapping[str, pl.LazyFrame], policy: LeakageCfg
) -> dict[str, list[str]]:
    """Columnas de fecha (o de año) con centinelas en más de ``sentinel_flag_min_rate`` filas.

    Se calcula **en train** y se congela en el contrato, para que train, test y la API
    generen exactamente las mismas columnas.
    """
    year_min = policy.sentinel_before.year
    out: dict[str, list[str]] = {}
    for table, lf in tables.items():
        cols = lf.collect_schema()
        dates = [c for c, d in cols.items() if d == pl.Date]
        years = [y for y, _ in policy.year_month_dates.get(table, [])]
        exprs = [(pl.col(c) < policy.sentinel_before).mean().alias(c) for c in dates]
        exprs += [(pl.col(y) < year_min).mean().alias(y) for y in years]
        if not exprs:
            continue
        rates = lf.select(exprs).collect(engine="streaming").row(0, named=True)
        flagged = [
            c for c, r in rates.items() if r is not None and r > policy.sentinel_flag_min_rate
        ]
        if flagged:
            out[table] = flagged
    return out


# --------------------------------------------------------------------------- política
def _rule_after(rule: DropRowsRule, date_col: str) -> pl.Expr:
    """True si algún disparador de la regla es posterior a la decisión (nulos = no)."""
    conds = [pl.col(rule.date_col) > pl.col(date_col)] if rule.date_col else []
    conds += [_ym_index(y, m) > _decision_month(date_col) for y, m in rule.triggers_ym]
    return pl.any_horizontal(conds).fill_null(False)


def apply_policy(
    lf: pl.LazyFrame,
    base: pl.LazyFrame,
    table: str,
    policy: LeakageCfg,
    sentinel_flags: list[str] | None = None,
    drop_keys: pl.LazyFrame | None = None,
    id_col: str = "case_id",
    date_col: str = "date_decision",
) -> pl.LazyFrame:
    """Aplica la política a una tabla (estática o depth). Devuelve fechas en tiempo relativo.

    ``drop_keys``: claves ``(case_id, num_group1)`` de filas padre descartadas en ``strict``;
    se eliminan también de esta tabla (hija depth 2).
    """
    cols = lf.collect_schema()
    roles = date_roles(cols, policy)
    ym_pairs = [tuple(p) for p in policy.year_month_dates.get(table, [])]
    dd = pl.col(date_col)
    year_min = policy.sentinel_before.year

    lf = lf.join(base.select(id_col, date_col), on=id_col, how="left")
    if drop_keys is not None:
        lf = lf.join(drop_keys, on=[id_col, "num_group1"], how="anti")

    # 1. Higiene: flags de centinela (antes de anular) y centinelas a nulo
    flags = []
    for c in sentinel_flags or []:
        is_year = any(c == y for y, _ in ym_pairs)
        cond = pl.col(c) < year_min if is_year else pl.col(c) < policy.sentinel_before
        flags.append(cond.fill_null(False).cast(pl.Int8).alias(f"{c}{SENTINEL_SUFFIX}"))
    if flags:
        lf = lf.with_columns(flags)
    dates = [*roles["extraction"], *roles["contractual"], *roles["event"]]
    horizon = dd.dt.offset_by(f"{policy.max_future_years}y")
    hygiene = []
    for c in dates:
        bad = pl.col(c) < policy.sentinel_before
        if c in roles["contractual"]:
            bad = bad | (pl.col(c) > horizon)  # vencimientos a siglos vista: error de captura
        hygiene.append(_null_when(bad, c))
    for y, m in ym_pairs:
        hygiene += [_null_when(pl.col(y) < year_min, y), _null_when(pl.col(y) < year_min, m)]
    if hygiene:
        lf = lf.with_columns(hygiene)

    # 2. Solo strict
    if policy.mode == "strict":
        rule = policy.drop_rows_after.get(table)
        if rule is not None:
            lf = lf.filter(~_rule_after(rule, date_col))
        for r in policy.null_if_after.get(table, []):
            conds = [pl.col(t) > dd for t in r.triggers]
            conds += [_ym_index(y, m) > _decision_month(date_col) for y, m in r.triggers_ym]
            trig = pl.any_horizontal(conds).fill_null(False)
            targets = [*r.columns, *r.triggers, *(c for p in r.triggers_ym for c in p)]
            lf = lf.with_columns([_null_when(trig, c) for c in dict.fromkeys(targets)])
        events = [_null_when(pl.col(c) > dd, c) for c in roles["event"]]
        for y, m in ym_pairs:
            after = _ym_index(y, m) > _decision_month(date_col)
            events += [_null_when(after, y), _null_when(after, m)]
        if events:
            lf = lf.with_columns(events)

    # 3. Tiempo relativo: días/meses antes de la decisión; fuera fechas absolutas
    rel = [
        (dd - pl.col(c)).dt.total_days().alias(f"{c}_days")
        for c in [*roles["contractual"], *roles["event"]]
    ]
    rel += [(_decision_month(date_col) - _ym_index(y, m)).alias(f"{y}_months") for y, m in ym_pairs]
    drop = [*dates, *(c for p in ym_pairs for c in p), date_col]
    return lf.with_columns(rel).drop(drop)


def dropped_parent_keys(
    parent: pl.LazyFrame,
    base: pl.LazyFrame,
    rule: DropRowsRule,
    id_col: str = "case_id",
    date_col: str = "date_decision",
) -> pl.LazyFrame:
    """Claves (case_id, num_group1) de las filas padre que ``strict`` descarta."""
    return (
        parent.select(id_col, "num_group1", *rule.columns())
        .join(base.select(id_col, date_col), on=id_col, how="inner")
        .filter(_rule_after(rule, date_col))
        .select(id_col, "num_group1")
        .unique()
    )


def apply_policies(
    tables: Mapping[str, pl.LazyFrame],
    base: pl.LazyFrame,
    policy: LeakageCfg,
    sentinel_flags: Mapping[str, list[str]] | None = None,
    id_col: str = "case_id",
    date_col: str = "date_decision",
) -> dict[str, pl.LazyFrame]:
    """Aplica la política a un conjunto de tablas, propagando los descartes padre → hija."""
    sentinel_flags = sentinel_flags or {}
    drop_keys: dict[str, pl.LazyFrame] = {}
    if policy.mode == "strict":
        for parent, rule in policy.drop_rows_after.items():
            if parent in tables:
                keys = dropped_parent_keys(tables[parent], base, rule, id_col, date_col)
                for child in rule.children:
                    drop_keys[child] = keys
    return {
        t: apply_policy(
            lf, base, t, policy, sentinel_flags.get(t), drop_keys.get(t), id_col, date_col
        )
        for t, lf in tables.items()
    }
