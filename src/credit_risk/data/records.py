"""Tablas anchas con varios registros independientes por fila → tablas lógicas.

``credit_bureau_a_2`` guarda en cada fila ``(case_id, num_group1, num_group2)`` dos
registros sin relación entre sí: el mes de pago *j* de un contrato **activo** y el mes *j* de
un contrato **cerrado**. Comparten la posición, no el contrato. Tratar la fila como unidad
mezcla ambos registros. En ``strict``, por ejemplo, un mes activo posterior a la decisión
arrastraba consigo un mes cerrado legítimo (ADR-005).

``data.record_splits`` declara qué columnas forman cada registro. La tabla física se sustituye
por una tabla lógica por registro (``<tabla>_<registro>``), con las claves de posición y solo
las filas en las que ese registro existe. A partir de ahí la política anti-fuga, la agregación y
el contrato tratan cada tabla lógica como una tabla más.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import polars as pl

from credit_risk.data.load import Schema, scan_table

KEYS = ("case_id", "num_group1", "num_group2")

RecordSplits = Mapping[str, Mapping[str, list[str]]]


def logical_name(table: str, record: str) -> str:
    return f"{table}_{record}"


def _presence_cols(cols: list[str], dtypes: Mapping[str, pl.DataType]) -> list[str]:
    """Columnas que prueban que el registro existe: todas salvo las de texto.

    Las categóricas (``*M``) llevan el código de relleno ``a55475b1`` también cuando el
    registro no existe, así que no sirven para detectarlo.
    """
    return [c for c in cols if dtypes[c] != pl.String]


def validate_record_splits(splits: RecordSplits, schema: Schema) -> None:
    """Falla si un split no cubre todas las columnas de su tabla exactamente una vez.

    Una columna sin asignar desaparecería del pipeline sin aviso, y una asignada a dos
    registros se contaría dos veces.
    """
    errors = []
    for table, records in splits.items():
        if table not in schema:
            errors.append(f"tabla {table} no existe en el contrato")
            continue
        payload = [c for c in schema[table] if c not in KEYS]
        assigned = [c for cols in records.values() for c in cols]
        dup = sorted({c for c in assigned if assigned.count(c) > 1})
        missing = sorted(set(payload) - set(assigned))
        unknown = sorted(set(assigned) - set(payload))
        checks = {"duplicadas": dup, "sin asignar": missing, "inexistentes": unknown}
        errors += [f"{table}: columnas {k} {v}" for k, v in checks.items() if v]
        for name, cols in records.items():
            if not _presence_cols([c for c in cols if c in schema[table]], schema[table]):
                errors.append(f"{table}.{name}: sin columnas no categóricas (presencia)")
    if errors:
        raise ValueError("record_splits incoherente con el contrato: " + "; ".join(errors))


def split_schema(schema: Schema, splits: RecordSplits) -> Schema:
    """Contrato con las tablas lógicas en lugar de las físicas que se separan."""
    out = {t: cols for t, cols in schema.items() if t not in splits}
    for table, records in splits.items():
        keys = {k: schema[table][k] for k in KEYS if k in schema[table]}
        for name, cols in records.items():
            out[logical_name(table, name)] = keys | {c: schema[table][c] for c in cols}
    return out


def split_records(
    lf: pl.LazyFrame, table: str, records: Mapping[str, list[str]]
) -> dict[str, pl.LazyFrame]:
    """Una tabla lógica por registro: claves + sus columnas, solo filas donde existe."""
    dtypes = lf.collect_schema()
    keys = [k for k in KEYS if k in dtypes]
    out = {}
    for name, cols in records.items():
        present = pl.any_horizontal(pl.col(_presence_cols(cols, dtypes)).is_not_null())
        out[logical_name(table, name)] = lf.select(*keys, *cols).filter(present)
    return out


def expand_tables(
    tables: Mapping[str, pl.LazyFrame], splits: RecordSplits
) -> dict[str, pl.LazyFrame]:
    """Sustituye cada tabla física con split por sus tablas lógicas (mismo orden)."""
    out: dict[str, pl.LazyFrame] = {}
    for t, lf in tables.items():
        if t in splits:
            out |= split_records(lf, t, splits[t])
        else:
            out[t] = lf
    return out


def logical_tables(names: Iterable[str], splits: RecordSplits) -> list[str]:
    """Nombres de tabla tal y como los ve el pipeline: las físicas con split, por sus lógicas."""
    return [logical_name(t, r) if t in splits else t for t in names for r in splits.get(t, [None])]


def physical_name(name: str, splits: RecordSplits) -> str:
    """Tabla física de la que sale ``name`` (la propia si no es lógica)."""
    for table, records in splits.items():
        if name in (logical_name(table, r) for r in records):
            return table
    return name


def scan_tables(
    raw_dir: str | Path,
    split: str,
    names: Iterable[str],
    schema: Schema,
    splits: RecordSplits,
) -> dict[str, pl.LazyFrame]:
    """Lee tablas físicas o lógicas por nombre (las lógicas se derivan de su física)."""
    names = list(names)
    physical = dict.fromkeys(physical_name(n, splits) for n in names)
    scanned = {t: scan_table(raw_dir, split, t, schema[t]) for t in physical}
    expanded = expand_tables(scanned, {t: r for t, r in splits.items() if t in scanned})
    return {n: expanded[n] for n in names}
