"""Nombre técnico de una variable → texto legible, con ``feature_definitions.csv``.

Las variables del modelo son columnas de origen o agregados de ellas:

- estáticas: ``credamount_770A`` (la columna tal cual);
- un nivel: ``<tabla>_<columna>[_days|_months]_<agregado>``, p. ej.
  ``person_1_birth_259D_days_max``;
- dos niveles (ADR-007): ``<tabla>_<columna>_<agregado contrato>_<agregado caso>``, p. ej.
  ``credit_bureau_a_2_active_pmts_dpd_1073P_pos_share_mean``;
- recuentos: ``<tabla>_n_records``, ``<tabla>_n_groups``…

La descripción sale del diccionario oficial **corregido**: ``data.definition_swaps`` lista
los pares cuyas descripciones vienen intercambiadas (verificado con los datos en
``01_eda`` §c: ``pmts_month_158T`` ↔ ``pmts_month_706T``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

AGG_TEXT = {
    "min": "mínimo",
    "max": "máximo",
    "mean": "media",
    "sum": "suma",
    "std": "dispersión",
    "nunique": "nº de valores distintos",
    "first": "primer registro",
    "last": "último registro",
    "pos_share": "cuota de meses con incidencia",
    "last_pos": "antigüedad de la última incidencia",
    "n_groups_pos": "nº de contratos con incidencia",
}
COUNT_TEXT = {
    "n_records": "nº de registros",
    "n_groups": "nº de contratos",
    "n_mean": "meses por contrato (media)",
    "n_max": "meses por contrato (máximo)",
}
TABLE_TEXT = {
    "person_1": "personas de la solicitud",
    "person_2": "datos de las personas (detalle)",
    "applprev_1": "solicitudes previas",
    "applprev_2": "solicitudes previas (detalle)",
    "credit_bureau_a_1": "buró A, contratos",
    "credit_bureau_a_2_active": "buró A, pagos de contratos activos",
    "credit_bureau_a_2_closed": "buró A, pagos de contratos cerrados",
    "credit_bureau_b_1": "buró B, contratos",
    "credit_bureau_b_2": "buró B, pagos",
    "debitcard_1": "tarjetas de débito",
    "deposit_1": "depósitos",
    "other_1": "otros productos",
    "tax_registry_a_1": "registro fiscal A",
    "tax_registry_b_1": "registro fiscal B",
    "tax_registry_c_1": "registro fiscal C",
}
UNIT_TEXT = {"days": "días antes de la decisión", "months": "meses antes de la decisión"}


@dataclass(frozen=True)
class FeatureText:
    feature: str
    table: str | None
    column: str | None
    aggregation: str | None
    description: str

    @property
    def text(self) -> str:
        """Descripción del diccionario + agregado y fuente, p. ej. para un reason code."""
        extra = [x for x in (self.aggregation, TABLE_TEXT.get(self.table or "", self.table)) if x]
        return f"{self.description} ({', '.join(extra)})" if extra else self.description


def load_definitions(path: str | Path, swaps: Sequence[Sequence[str]] = ()) -> dict[str, str]:
    """Diccionario ``Variable → Description`` con los pares intercambiados corregidos."""
    df = pd.read_csv(path)
    out = dict(zip(df["Variable"], df["Description"].str.strip(), strict=True))
    for a, b in swaps:
        if a in out and b in out:
            out[a], out[b] = out[b], out[a]
    return out


class FeatureDictionary:
    def __init__(self, definitions: dict[str, str], tables: Sequence[str]):
        self.definitions = definitions
        self.tables = sorted(tables, key=len, reverse=True)  # el prefijo más largo gana
        self._columns = sorted(definitions, key=len, reverse=True)

    def describe(self, feature: str) -> FeatureText:
        table = next((t for t in self.tables if feature.startswith(f"{t}_")), None)
        rest = feature[len(table) + 1 :] if table else feature
        if table and rest in COUNT_TEXT:
            return FeatureText(feature, table, None, None, COUNT_TEXT[rest].capitalize())
        column = next((c for c in self._columns if rest == c or rest.startswith(f"{c}_")), None)
        if column is None:
            return FeatureText(feature, table, None, None, feature)
        tail = [t for t in rest[len(column) :].split("_") if t]
        unit = tail.pop(0) if tail and tail[0] in UNIT_TEXT else None
        aggs, i = [], 0
        while i < len(tail):  # agregados de dos palabras primero (pos_share, n_groups_pos…)
            for size in (3, 2, 1):
                key = "_".join(tail[i : i + size])
                if key in AGG_TEXT:
                    aggs.append(AGG_TEXT[key])
                    i += size
                    break
            else:
                aggs.append(tail[i])
                i += 1
        desc = self.definitions[column].rstrip(".")
        if unit:
            desc = f"{desc}, en {UNIT_TEXT[unit]}"
        # dos niveles: "media por caso del máximo por contrato"
        agg = " → ".join(aggs) if aggs else None
        return FeatureText(feature, table, column, agg, desc)

    def text(self, feature: str) -> str:
        return self.describe(feature).text
