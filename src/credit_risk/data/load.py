"""Lectura de los parquet de la competición.

Cada tabla puede venir partida en varios ficheros (p. ej. ``train_applprev_1_0.parquet``,
``train_applprev_1_1.parquet``). Se leen en modo *lazy* con Polars para no cargar
decenas de GB en memoria.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

# Sufijos de columna que usa Home Credit para indicar el tipo de variable
DATE_SUFFIX = "D"
CATEGORICAL_SUFFIXES = ("M",)
NUMERIC_SUFFIXES = ("A", "P", "L", "T")


def _cast_by_suffix(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aplica tipos según la convención de sufijos de la competición."""
    exprs = []
    for name, dtype in lf.collect_schema().items():
        if name.endswith(DATE_SUFFIX) or name == "date_decision":
            exprs.append(pl.col(name).cast(pl.Date, strict=False))
        elif name.endswith(NUMERIC_SUFFIXES) and dtype == pl.Utf8:
            exprs.append(pl.col(name).cast(pl.Float64, strict=False))
        elif name.endswith(CATEGORICAL_SUFFIXES):
            exprs.append(pl.col(name).cast(pl.Utf8))
    return lf.with_columns(exprs) if exprs else lf


def scan_table(raw_dir: str | Path, split: str, table: str) -> pl.LazyFrame:
    """Devuelve un LazyFrame con todos los trozos de ``{split}_{table}*.parquet``."""
    raw_dir = Path(raw_dir) / split
    files = sorted(raw_dir.glob(f"{split}_{table}*.parquet"))
    if not files:
        raise FileNotFoundError(f"No se encontraron ficheros para {split}/{table} en {raw_dir}")
    return _cast_by_suffix(pl.scan_parquet(files))


def scan_base(raw_dir: str | Path, split: str) -> pl.LazyFrame:
    """Tabla base: case_id, date_decision, MONTH, WEEK_NUM y target (solo en train)."""
    return scan_table(raw_dir, split, "base")
