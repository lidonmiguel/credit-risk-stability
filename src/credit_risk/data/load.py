"""Lectura de los parquet de la competición con un contrato de esquema.

Cada tabla puede venir partida en varios ficheros (``train_applprev_1_0.parquet``,
``train_applprev_1_1.parquet``…) y los trozos no comparten esquema: hay columnas tipadas
``Null`` (vacías en ese trozo), enteros que en otro trozo son ``Float64`` y fechas guardadas
como texto o, si están vacías, como ``double``.

Por eso el tipo de cada columna se **infiere de train** (solo metadatos), se persiste en
``artifacts/schema.json`` y se aplica a cada trozo antes de concatenar. Ese fichero es el
contrato de entrada del modelo: el mismo que aplicará la API.

Las conversiones son estrictas: un valor que no encaja en el contrato hace fallar la
lectura en vez de convertirse en nulo silenciosamente.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import polars as pl

SCHEMA_VERSION = 1
DATE_FORMAT = "%Y-%m-%d"
DATE_SUFFIX = "D"
DATE_COLS = frozenset({"date_decision"})
# Claves y columnas de control: siempre enteras, aunque algún trozo las traiga como Float64
INT_COLS = frozenset({"case_id", "num_group1", "num_group2", "WEEK_NUM", "MONTH", "target"})
# Columnas que solo existen en train: no se rellenan con nulos en test
TRAIN_ONLY_COLS = frozenset({"target"})

_DTYPES: dict[str, pl.DataType] = {
    "Int64": pl.Int64(),
    "Float64": pl.Float64(),
    "String": pl.String(),
    "Boolean": pl.Boolean(),
    "Date": pl.Date(),
}

TableSchema = dict[str, pl.DataType]
Schema = dict[str, TableSchema]


# --------------------------------------------------------------------------- ficheros
def _chunk_index(path: Path) -> int:
    m = re.search(r"_(\d+)\.parquet$", path.name)
    return int(m.group(1)) if m else -1


def table_files(raw_dir: str | Path, split: str, table: str) -> list[Path]:
    """Trozos de ``{split}_{table}.parquet`` / ``{split}_{table}_N.parquet``, en orden.

    El patrón es exacto: ``credit_bureau_a_1`` no captura ``credit_bureau_a_10``.
    """
    folder = Path(raw_dir) / split
    pat = re.compile(rf"^{re.escape(split)}_{re.escape(table)}(?:_\d+)?\.parquet$")
    files = [f for f in folder.glob(f"{split}_{table}*.parquet") if pat.match(f.name)]
    return sorted(files, key=lambda f: (_chunk_index(f), f.name))


# --------------------------------------------------------------------------- esquema
def _is_date(col: str) -> bool:
    return col in DATE_COLS or col.endswith(DATE_SUFFIX)


def resolve_dtype(col: str, observed: Iterable[pl.DataType]) -> pl.DataType:
    """Tipo de contrato de una columna a partir de los tipos vistos en los trozos de train."""
    if col in INT_COLS:
        return pl.Int64()
    if _is_date(col):
        return pl.Date()
    seen = {d for d in observed if d != pl.Null}
    if not seen or pl.String in seen:
        # Texto (p. ej. categóricas *L/*T) o columna siempre vacía: String no pierde nada
        return pl.String()
    if seen == {pl.Boolean}:
        return pl.Boolean()
    if any(d.is_float() for d in seen) or pl.Boolean in seen:
        return pl.Float64()
    return pl.Int64()


def infer_table_schema(raw_dir: str | Path, table: str, split: str = "train") -> TableSchema:
    """Infiere el esquema de una tabla leyendo solo los metadatos de sus trozos."""
    files = table_files(raw_dir, split, table)
    if not files:
        raise FileNotFoundError(f"No se encontraron ficheros para {split}/{table} en {raw_dir}")
    observed: dict[str, list[pl.DataType]] = {}
    for f in files:
        for col, dtype in pl.scan_parquet(f).collect_schema().items():
            observed.setdefault(col, []).append(dtype)
    return {col: resolve_dtype(col, dtypes) for col, dtypes in observed.items()}


def build_schema(raw_dir: str | Path, tables: Iterable[str]) -> Schema:
    return {t: infer_table_schema(raw_dir, t, "train") for t in tables}


def save_schema(
    schema: Schema, path: str | Path, sentinel_flags: dict[str, list[str]] | None = None
) -> Path:
    """Guarda el contrato. ``sentinel_flags``: columnas que generan ``<col>_is_sentinel``,
    decididas en train (ver ``data.leakage.sentinel_flag_columns``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SCHEMA_VERSION,
        "date_format": DATE_FORMAT,
        "tables": {t: {c: str(d) for c, d in cols.items()} for t, cols in schema.items()},
        "sentinel_flags": sentinel_flags or {},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def load_schema(path: str | Path) -> Schema:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != SCHEMA_VERSION:
        raise ValueError(f"Versión de esquema no soportada: {payload.get('version')}")
    return {t: {c: _DTYPES[d] for c, d in cols.items()} for t, cols in payload["tables"].items()}


def load_sentinel_flags(path: str | Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8")).get("sentinel_flags", {})


# --------------------------------------------------------------------------- lectura
def _conform_expr(col: str, src: pl.DataType, dst: pl.DataType) -> pl.Expr:
    c = pl.col(col)
    if src == dst:
        return c
    if dst == pl.Date:
        if src == pl.String:
            return c.str.to_date(DATE_FORMAT)
        if src == pl.Null:
            return c.cast(pl.Date)
        # Fechas vacías guardadas como número: solo se aceptan nulos; cualquier valor
        # real hace fallar to_date en lugar de inventar una interpretación.
        return (
            pl.when(c.is_null())
            .then(pl.lit(None, dtype=pl.Date))
            .otherwise(c.cast(pl.String).str.to_date(DATE_FORMAT))
        )
    return c.cast(dst)  # estricto: falla si un valor no es representable


def conform(lf: pl.LazyFrame, schema: TableSchema) -> pl.LazyFrame:
    """Aplica el contrato: tipos, orden de columnas, columnas ausentes como nulos.

    Las columnas que no están en el contrato se descartan.
    """
    src = lf.collect_schema()  # solo metadatos, no lee datos
    exprs = []
    for col, dst in schema.items():
        if col in src:
            exprs.append(_conform_expr(col, src[col], dst).alias(col))
        elif col not in TRAIN_ONLY_COLS:
            exprs.append(pl.lit(None, dtype=dst).alias(col))
    return lf.select(exprs)


def scan_table(
    raw_dir: str | Path, split: str, table: str, schema: TableSchema | None = None
) -> pl.LazyFrame:
    """LazyFrame con todos los trozos de la tabla conformados al esquema (de train por defecto)."""
    files = table_files(raw_dir, split, table)
    if not files:
        raise FileNotFoundError(f"No se encontraron ficheros para {split}/{table} en {raw_dir}")
    if schema is None:
        schema = infer_table_schema(raw_dir, table, "train")
    return pl.concat([conform(pl.scan_parquet(f), schema) for f in files], how="vertical")


def scan_base(raw_dir: str | Path, split: str, schema: TableSchema | None = None) -> pl.LazyFrame:
    """Tabla base: case_id, date_decision, MONTH, WEEK_NUM y target (solo en train)."""
    return scan_table(raw_dir, split, "base", schema)
