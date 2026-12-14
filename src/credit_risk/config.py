"""Carga de configuración YAML con valores tipados."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class Paths(BaseModel):
    raw: Path
    interim: Path
    processed: Path
    reports: Path
    schema_path: Path = Path("artifacts/schema.json")  # contrato de entrada (versionado)
    artifacts: Path = Path("artifacts")  # listas de features versionadas (ADR-006)
    models: Path = Path("models")  # modelo final, calibrador y predicciones (no versionado)


class DataCfg(BaseModel):
    id_col: str = "case_id"
    target_col: str = "target"
    week_col: str = "WEEK_NUM"
    date_col: str = "date_decision"
    static_tables: list[str] = []  # depth 0: una fila por caso, se unen 1:1
    depth_tables: list[str] = []  # depth 1/2: se agregan a nivel case_id
    # Tablas anchas con varios registros independientes por fila: tabla → registro → columnas.
    # Cada registro pasa a ser una tabla lógica <tabla>_<registro> (data.records).
    record_splits: dict[str, dict[str, list[str]]] = {}
    # Códigos de relleno de las categóricas que significan "sin dato" (no son una categoría)
    missing_codes: list[str] = []
    # Diccionario oficial y pares cuyas descripciones vienen intercambiadas (01_eda §c)
    definitions_path: Path = Path("data/raw/feature_definitions.csv")
    definition_swaps: list[tuple[str, str]] = []


class SplitCfg(BaseModel):
    n_folds: int = 5
    valid_weeks: int = 10
    gap_weeks: int = 2
    holdout_weeks: int = 15
    # Semanas de desarrollo (inclusive) donde se ajusta la calibración: tras el cambio de
    # tasa base post-COVID (02_temporal_drift §c). Nunca semanas del OOT.
    calibration_weeks: tuple[int, int] | None = None


class StabilityCfg(BaseModel):
    """Reglas de estabilidad por variable (02_temporal_drift, reports/feature_stability.csv)."""

    reference_weeks: int = 20  # primeras N semanas de desarrollo = referencia del PSI
    psi_review: float = 0.10
    psi_drop: float = 0.25
    min_gini: float = 0.01  # Gini univariante medio (orientado) mínimo
    max_relative_decay: float = 0.5  # caída del Gini a lo largo del periodo / Gini medio
    coverage_tol: float = 0.20  # cambio de cobertura referencia → últimas semanas
    last_weeks: int = 10  # semanas finales del desarrollo para medir la cobertura actual
    # Sospecha de fuga por desfase (02 §a): drop automático o review (+ ablación). Por defecto
    # review: la prueba no detecta los controles positivos ni separa el cambio de año (ADR-006)
    lag_suspect_action: Literal["drop", "review"] = "review"
    # Serie de desfase de extracción (02 §a): tabla (lógica) y par año/mes de sus registros
    lag_table: str | None = None
    lag_year_month: tuple[str, str] | None = None


class FeatureOverride(BaseModel):
    """Decisión manual sobre una variable; prevalece sobre las reglas y queda en el artefacto."""

    action: Literal["keep", "drop"]
    reason: str


class SelectionCfg(BaseModel):
    """Reglas de selección R1–R5 (features.build, ADR-006). Todo con semanas de desarrollo."""

    # R1: reloj encubierto. *_days cuya mediana semanal sigue al calendario y cuyos valores derivan
    calendar_rho: float = 0.8
    calendar_psi_value: float = 0.25
    # R3: el scorecard exige un signo estable (cuota de semanas con Gini orientado > 0)
    min_sign_stability: float = 0.75
    # R4: disponibilidad de la fuente
    min_presence: float = 0.01  # cobertura semanal a partir de la cual la fuente "existe"
    overlap_coverage: tuple[float, float] = (0.05, 0.95)  # semanas donde coexisten con/sin
    min_overlap_weeks: int = 20
    min_effect_retention: float = 0.5  # efecto dentro de semana / efecto marginal (log-odds)
    # Semanas mínimas tras la aparición para entrenar en ventana; None = derivado de split
    min_window_weeks: int | None = None
    # R5: redundancia
    redundancy_corr: float = 0.9
    corr_sample: int = 200_000
    overrides: dict[str, FeatureOverride] = {}
    # R0: atributos protegidos (columnas base). Nunca son input del modelo, en ninguna
    # agregación; se usan solo para medir el impacto en equidad (semana 4)
    protected_attributes: list[str] = []


class TwoLevelSpec(BaseModel):
    """Agregación en dos niveles de una tabla depth 2: registro → contrato → caso (ADR-005).

    ``time_col``: antigüedad del registro respecto a la decisión (meses o días, ya relativa).
    ``flag_cols``: columnas de morosidad (> 0 = incidencia): cuota de registros con incidencia
    y recencia de la última. ``windows``: ventanas en las unidades de ``time_col``.
    """

    group_col: str = "num_group1"
    time_col: str | None = None
    flag_cols: list[str] = []
    windows: list[float] = []


class MonotoneCfg(BaseModel):
    """Restricciones de monotonía del GBDT derivadas de la WoE monótona (features/monotone.py)."""

    min_rho: float = 0.8  # |Spearman| tramo ↔ tasa de impago para considerar clara la tendencia
    n_blocks: int = 4  # bloques temporales en los que la dirección debe mantenerse
    max_bins: int = 10
    min_bin_share: float = 0.05
    sample: int = 400_000  # casos (submuestra sistemática) de las semanas del modelo final


class FeaturesCfg(BaseModel):
    max_missing_rate: float = 0.95
    min_iv: float = 0.02
    drop_high_psi: float = 0.25
    stability: StabilityCfg = StabilityCfg()
    selection: SelectionCfg = SelectionCfg()
    monotone: MonotoneCfg = MonotoneCfg()
    # Informe de las estáticas (02_temporal_drift) y de las agregadas (`credit-risk stability`)
    stability_report: Path = Path("reports/feature_stability.csv")
    stability_report_agg: Path = Path("reports/feature_stability_agg.csv")
    # Tablas depth 2 lógicas → agregación en dos niveles; el resto de depth, en uno
    two_level: dict[str, TwoLevelSpec] = {}
    # Lotes de case_id (case_id % n) en los que se construye la tabla de features: acota la
    # memoria (credit_bureau_a_2 tiene 188 M de filas) y escribe el dataset por partes
    case_batches: int = 8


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
    """Informe semanal (ADR-010). Referencia = ventana de calibración (split.calibration_weeks)."""

    psi_bins: int = 10
    psi_warning: float = 0.10
    psi_alert: float = 0.25
    top_features: int = 20  # CSI de las N variables con más |SHAP| medio
    gini_drop_warning: float = 0.05  # caída del Gini semanal frente a la referencia
    gini_drop_alert: float = 0.10
    oe_warning: float = 0.10  # |O/E − 1|, además de |z| ≥ z_warning
    oe_alert: float = 0.20
    z_warning: float = 2.0
    z_alert: float = 3.0
    min_expected: float = 10.0  # impagos esperados mínimos para evaluar el O/E de un grupo
    recalibration_window: int = 8  # challenger: Platt con las últimas N semanas etiquetadas
    label_lag_weeks: list[int] = Field(default_factory=lambda: [0, 4])  # 0 = ideal; 4 = realista
    out_dir: Path = Path("reports/monitoring")
    # Control de entrada fail-loud (monitoring.input_checks): nulos por variable vs el OOT
    input_null_tol_min: float = 0.20
    input_null_tol_mult: float = 1.5  # × máx. desviación semanal en las últimas N semanas
    input_null_var_weeks: int = 32
    input_full_null_ref: float = 0.90
    input_full_null_p: float = 1e-6
    input_min_rows: int = 500


class TrackingCfg(BaseModel):
    # MLflow ≥ 3.x: el backend de ficheros (./mlruns) está en mantenimiento → SQLite local
    mlflow_uri: str = "sqlite:///mlflow.db"
    artifact_location: str = "mlartifacts"  # artefactos de los runs (local, no versionado)
    experiment: str = "credit-risk-stability"
    registered_model: str = "credit-risk-pd"


class ExplainCfg(BaseModel):
    """Reason codes (ADR-009): la carta lleva los mismos motivos que el registro interno."""

    reason_codes: int = 4
    # Redacción neutra por variable para la carta. Solo cambia el texto, nunca qué motivos salen.
    reason_wording: dict[str, str] = Field(default_factory=dict)


class StrategyCfg(BaseModel):
    """Corte de negocio (semana 4): fijado en la ventana de calibración y aplicado al OOT."""

    approval_rate: float = 0.80  # aprobación automática en la ventana de calibración
    review_rate: float = 0.10  # franja siguiente: revisión manual
    base_score: float = 600  # convención de scorecard para las bandas de score
    base_odds: float = 50
    pdo: float = 20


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
    strategy: StrategyCfg = StrategyCfg()
    explain: ExplainCfg = ExplainCfg()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    return Config(**load_yaml(path))
