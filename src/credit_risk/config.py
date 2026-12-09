"""Carga de configuración YAML con valores tipados."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, model_validator


class Paths(BaseModel):
    raw: Path
    interim: Path
    processed: Path
    reports: Path
    schema_path: Path = Path("artifacts/schema.json")  # contrato de entrada (versionado)


class DataCfg(BaseModel):
    id_col: str = "case_id"
    target_col: str = "target"
    week_col: str = "WEEK_NUM"
    date_col: str = "date_decision"
    static_tables: list[str] = []  # depth 0: una fila por caso, se unen 1:1
    depth_tables: list[str] = []  # depth 1/2: se agregan a nivel case_id


class SplitCfg(BaseModel):
    n_folds: int = 5
    valid_weeks: int = 10
    gap_weeks: int = 2
    holdout_weeks: int = 15


class StabilityCfg(BaseModel):
    """Reglas de estabilidad por variable (02_temporal_drift, reports/feature_stability.csv)."""

    reference_weeks: int = 20  # primeras N semanas de desarrollo = referencia del PSI
    psi_review: float = 0.10
    psi_drop: float = 0.25
    min_gini: float = 0.01  # Gini univariante medio (orientado) mínimo
    max_relative_decay: float = 0.5  # caída del Gini a lo largo del periodo / Gini medio
    coverage_tol: float = 0.20  # cambio de cobertura referencia → últimas semanas
    last_weeks: int = 10  # semanas finales del desarrollo para medir la cobertura actual


class FeaturesCfg(BaseModel):
    max_missing_rate: float = 0.95
    min_iv: float = 0.02
    drop_high_psi: float = 0.25
    stability: StabilityCfg = StabilityCfg()


class DropRowsRule(BaseModel):
    """strict: descarta las filas con algún disparador posterior a la decisión (y sus hijas).

    Disparadores: una columna fecha (``date_col``) y/o pares año/mes (``triggers_ym``).
    Se descarta la fila (no se anula) cuando contarla ya sería información del futuro.
    """

    date_col: str | None = None
    triggers_ym: list[tuple[str, str]] = []
    children: list[str] = []  # tablas depth 2 colgadas de (case_id, num_group1)

    @model_validator(mode="after")
    def _has_trigger(self) -> DropRowsRule:
        if self.date_col is None and not self.triggers_ym:
            raise ValueError("drop_rows_after necesita date_col o triggers_ym")
        return self

    def columns(self) -> list[str]:
        return [
            *([self.date_col] if self.date_col else []),
            *(c for p in self.triggers_ym for c in p),
        ]


class NullIfAfterRule(BaseModel):
    """strict: si algún disparador de la fila es posterior a la decisión, anula ``columns``."""

    triggers: list[str] = []  # columnas Date
    triggers_ym: list[tuple[str, str]] = []  # pares (año, mes)
    columns: list[str]


class LeakageCfg(BaseModel):
    """Política anti-fuga (ADR-005).

    - ``strict`` (champion): se anula todo lo que no se conocía en ``date_decision``.
    - ``competition`` (experimento): datos tal como los publica Kaggle, con la ventana de
      extracción de +14 días; sirve para cuantificar cuánto Gini "regala" la fuga.
    En ambos modos: centinelas a nulo, fechas contractuales absurdas a nulo, sellos de
    extracción excluidos y todas las fechas convertidas a tiempo relativo a la decisión.
    """

    mode: Literal["strict", "competition"] = "strict"
    max_future_years: int = 30
    sentinel_before: dt.date = dt.date(1901, 1, 1)
    sentinel_flag_min_rate: float = 0.01
    extraction_dates: list[str] = []
    contractual_dates: list[str] = []
    year_month_dates: dict[str, list[tuple[str, str]]] = {}
    drop_rows_after: dict[str, DropRowsRule] = {}
    null_if_after: dict[str, list[NullIfAfterRule]] = {}


class MonitoringCfg(BaseModel):
    psi_bins: int = 10
    psi_warning: float = 0.10
    psi_alert: float = 0.25


class TrackingCfg(BaseModel):
    mlflow_uri: str = "mlruns"
    experiment: str = "credit-risk-stability"
    registered_model: str = "credit-risk-pd"


class Config(BaseModel):
    project: str
    seed: int = 42
    paths: Paths
    data: DataCfg
    split: SplitCfg
    features: FeaturesCfg
    leakage: LeakageCfg = LeakageCfg()
    monitoring: MonitoringCfg
    tracking: TrackingCfg


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    return Config(**load_yaml(path))
