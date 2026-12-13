"""Análisis de equidad por grupos (edad, sexo, tipo de ingresos).

Los atributos protegidos (sexo, género) **no son input del modelo** (R0, ADR-009), pero sí se
mide el impacto del modelo sobre ellos: con la decisión al corte de negocio y con la PD
calibrada.

Métricas por grupo:

- **Tasa de aprobación** al corte de negocio y **adverse impact ratio** (AIR): tasa del grupo
  / tasa del grupo más aprobado. Regla de los 4/5: AIR < 0,8 es una alerta de impacto
  dispar que hay que justificar (no es por sí sola discriminación: puede reflejar riesgo real).
- **Bad-approved:** malos aprobados / malos del grupo (riesgo asumido).
- **Good-rejected:** buenos denegados / buenos del grupo (oportunidad perdida; si es mucho
  mayor en un grupo, el modelo le exige más a igual comportamiento).
- **O/E:** impagos observados / esperados (suma de la PD). O/E < 1 en un grupo = el modelo le
  sobreestima el riesgo (le penaliza); O/E > 1 = lo subestima.
- **AUC** dentro del grupo (capacidad de ordenar dentro de él).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

AGE_BANDS = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def applicant_attributes(raw_dir: str | Path, split: str = "train") -> pd.DataFrame:
    """Atributos del titular (``person_1``, ``num_group1`` = 0) para el análisis de equidad:
    edad en la fecha de decisión, tramo de edad, sexo y tipo de ingresos.

    Se leen de los datos en crudo y **nunca** pasan por el pipeline de features.
    """
    raw = Path(raw_dir) / split
    person = (
        pl.scan_parquet(raw / f"{split}_person_1.parquet")
        .filter(pl.col("num_group1") == 0)
        .select(
            "case_id",
            pl.col("birth_259D").str.to_date(strict=False).alias("birth"),
            pl.col("sex_738L").alias("sex"),
            pl.col("incometype_1044T").alias("income_type"),
        )
    )
    base = pl.scan_parquet(raw / f"{split}_base.parquet").select(
        "case_id", pl.col("date_decision").str.to_date(strict=False).alias("decision")
    )
    df = (
        base.join(person, on="case_id", how="left")
        .with_columns(
            ((pl.col("decision") - pl.col("birth")).dt.total_days() / 365.25).alias("age")
        )
        .select("case_id", "age", "sex", "income_type")
        .collect()
        .to_pandas()
    )
    df["age_band"] = pd.cut(df["age"], AGE_BANDS, labels=AGE_LABELS, right=False)
    # HANDICAPPED (1 caso) se une a HANDICAPPED_2: un grupo de 1 no admite métricas
    df["income_type"] = df["income_type"].replace({"HANDICAPPED": "HANDICAPPED_2"})
    return df


def group_report(
    df: pd.DataFrame,
    group_col: str,
    approved_col: str = "approved",
    target_col: str = "target",
    pd_col: str = "pd",
    min_n: int = 500,
) -> pd.DataFrame:
    """Métricas por grupo (ver el docstring del módulo). Grupos con < ``min_n`` casos se
    marcan (``small``): sus tasas tienen intervalos demasiado anchos para concluir."""
    rows = []
    for grp, g in df.groupby(group_col, observed=True):
        approved = g[approved_col].astype(bool)
        bad = g[target_col] == 1
        rows.append(
            {
                group_col: grp,
                "n": len(g),
                "share": len(g) / len(df),
                "default_rate": bad.mean(),
                "approval_rate": approved.mean(),
                "bad_approved": (approved & bad).sum() / max(bad.sum(), 1),
                "good_rejected": (~approved & ~bad).sum() / max((~bad).sum(), 1),
                "default_rate_approved": g.loc[approved, target_col].mean(),
                "oe": bad.sum() / max(g[pd_col].sum(), 1e-12),
                "auc": roc_auc_score(g[target_col], g[pd_col])
                if g[target_col].nunique() > 1
                else np.nan,
                "small": len(g) < min_n,
            }
        )
    out = pd.DataFrame(rows)
    ref = out.loc[~out["small"], "approval_rate"].max()
    out["air"] = out["approval_rate"] / ref  # Adverse Impact Ratio (regla de los 4/5)
    out["air_alert"] = (out["air"] < 0.8) & ~out["small"]
    return out
