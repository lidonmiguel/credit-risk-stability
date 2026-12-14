"""Registros crudos de una solicitud → ficheros con el contrato de ``artifacts/schema.json``.

La API no recibe variables ya calculadas, sino los **registros crudos** de las tablas (los
mismos que Kaggle entrega por caso). Así las variables se calculan con el mismo código que en
entrenamiento y en Kaggle (``cli.build_features``): no hay una segunda implementación que
pueda divergir (*training/serving skew*).

- ``validate_tables``: valida contra el contrato, con todos los errores a la vez y su ruta
  (tabla, registro, columna). Tablas o columnas desconocidas son error: una errata en un
  nombre no debe convertirse en silencio en una columna nula. Los tipos se convierten con las
  mismas reglas estrictas que ``data.load.conform``.
- ``write_split``: escribe **todas** las tablas del contrato (vacías si la solicitud no trae
  registros), como el layout de Kaggle: ``<root>/<split>/<split>_<tabla>.parquet``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from credit_risk.data.load import TRAIN_ONLY_COLS, Schema, conform

BASE = "base"


class ContractError(ValueError):
    def __init__(self, errors: list[dict[str, Any]]):
        self.errors = errors
        super().__init__(f"{len(errors)} errores de contrato: {errors[:3]}")


def base_frame(case_id: int, date_decision: date, schema: Schema) -> pl.DataFrame:
    """Tabla base de una solicitud. ``WEEK_NUM`` y ``MONTH`` solo identifican el periodo en
    los datos de Kaggle; no son variables del modelo (se rellenan para cumplir el contrato)."""
    month = date_decision.year * 100 + date_decision.month
    row = {"case_id": case_id, "date_decision": date_decision, "MONTH": month, "WEEK_NUM": 0}
    cols = {c: d for c, d in schema[BASE].items() if c not in TRAIN_ONLY_COLS}
    return pl.DataFrame([row]).select([pl.col(c).cast(d) for c, d in cols.items()])


def validate_tables(
    case_id: int,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    schema: Schema,
    id_col: str = "case_id",
) -> dict[str, pl.DataFrame]:
    """Registros por tabla → DataFrames con los tipos del contrato, o ``ContractError``."""
    errors: list[dict[str, Any]] = []
    out: dict[str, pl.DataFrame] = {}
    for table, records in tables.items():
        if table == BASE or table not in schema:
            msg = "la tabla base se forma con case_id y date_decision" if table == BASE else (
                "tabla desconocida")  # fmt: skip
            errors.append({"loc": [table], "msg": msg})
            continue
        ts = schema[table]
        rows = []
        for i, rec in enumerate(records):
            unknown = sorted(set(rec) - set(ts))
            train_only = sorted(set(rec) & TRAIN_ONLY_COLS)
            for c in unknown:
                errors.append({"loc": [table, i, c], "msg": "columna desconocida"})
            for c in train_only:
                errors.append({"loc": [table, i, c], "msg": "solo existe en entrenamiento"})
            if rec.get(id_col, case_id) != case_id:
                errors.append({"loc": [table, i, id_col], "msg": f"distinto de {case_id}"})
            rows.append({**rec, id_col: case_id})
        if not rows:
            continue
        cols = sorted({c for r in rows for c in r} & set(ts))
        typed = {}
        for c in cols:
            values = [r.get(c) for r in rows]
            try:
                s = pl.Series(c, values, strict=False) if c != id_col else pl.Series(c, values)
                bad_type = s.dtype == pl.Object or (
                    s.dtype == pl.String and ts[c] in (pl.Float64, pl.Int64, pl.Boolean)
                )
                if bad_type:
                    raise TypeError(f"se esperaba {ts[c]}")
                typed[c] = conform(pl.DataFrame([s]).lazy(), {c: ts[c]}).collect()[c]
            except Exception as exc:  # noqa: BLE001 - se reporta columna a columna
                errors.append({"loc": [table, c], "msg": f"tipo inválido ({ts[c]}): {exc}"[:200]})
        if len(typed) == len(cols):
            out[table] = pl.DataFrame(typed)
    if errors:
        raise ContractError(errors)
    return out


def write_split(
    root: str | Path,
    split: str,
    base: pl.DataFrame,
    frames: Mapping[str, pl.DataFrame],
    schema: Schema,
) -> Path:
    """Escribe base + todas las tablas del contrato (vacías si no hay registros)."""
    folder = Path(root) / split
    folder.mkdir(parents=True, exist_ok=True)
    for table, ts in schema.items():
        cols = {c: d for c, d in ts.items() if c not in TRAIN_ONLY_COLS}
        if table == BASE:
            df = base
        elif table in frames:
            df = conform(frames[table].lazy(), cols).collect()
        else:
            df = pl.DataFrame(schema=cols)
        df.write_parquet(folder / f"{split}_{table}.parquet")
    return folder
