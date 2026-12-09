"""Informe de estabilidad por variable (``reports/feature_stability*.csv``) a escala.

Mismo cálculo que ``notebooks/02_temporal_drift.ipynb`` §a–b para las tablas estáticas, pero
por lotes de columnas: la tabla de casos agregada tiene ~1.000 variables y no cabe entera en
memoria. Solo usa semanas de desarrollo (D1, ADR-005); el OOT no interviene.

Diferencia con el notebook: la prueba de desfase se calcula solo en ``strict`` (Spearman
descriptiva + discontinuidad en el reinicio). Las versiones ``competition`` y
``competition − strict`` exigirían construir el dataset de competición entero, y la prueba ya
no decide nada: solo marca ``review`` (ADR-006).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from credit_risk.config import SelectionCfg, StabilityCfg
from credit_risk.features.build import is_relative_time
from credit_risk.monitoring import temporal as tm

# Columnas del CSV, en el orden del notebook 02 §b
STABILITY_COLUMNS = [
    "feature",
    "source",
    "flag",
    "reason",
    "psi_max",
    "psi_mean",
    "psi_value_mean",
    "coverage_ref",
    "coverage_last",
    "gini_mean",
    "gini_pos_share",
    "gini_slope",
    "decay",
    "lag_corr",
    "lag_corr_lo",
    "lag_corr_hi",
    "reset_jump",
    "reset_z",
    "lag_tests",
    "calendar_rho",
    "onset_week",
    "appears",
    "overlap_weeks",
    "log_or_marginal",
    "log_or_marginal_se",
    "log_or_within",
    "log_or_within_se",
    "retention",
    "n_weeks",
]


_TEXT_COLUMNS = {"feature", "source", "flag", "reason", "lag_tests"}
_INT_COLUMNS = {"onset_week", "overlap_weeks", "n_weeks"}


def read_stability_report(path) -> pl.DataFrame:
    """Lee un CSV de estabilidad con tipos fijos: una columna vacía en un informe (p. ej. sin
    prueba de desfase) no debe leerse como texto y romper la unión con otro."""
    df = pl.read_csv(path, infer_schema_length=None)
    casts = []
    for c in df.columns:
        if c == "appears":
            casts.append(pl.col(c).cast(pl.String).str.to_lowercase().eq("true").alias(c))
        elif c in _INT_COLUMNS:
            casts.append(pl.col(c).cast(pl.Float64).cast(pl.Int64))
        elif c not in _TEXT_COLUMNS:
            casts.append(pl.col(c).cast(pl.Float64))
        else:
            casts.append(pl.col(c).cast(pl.String))
    return df.with_columns(casts)


@dataclass(frozen=True)
class StabilityWeeks:
    """Semanas de desarrollo (0..last_dev), referencia del PSI y evaluación (el resto)."""

    dev: list[int]
    ref: list[int]
    eval: list[int]

    @classmethod
    def from_last_dev(cls, last_dev_week: int, reference_weeks: int) -> StabilityWeeks:
        dev = list(range(last_dev_week + 1))
        ref = dev[:reference_weeks]
        return cls(dev, ref, [w for w in dev if w not in ref])


@dataclass(frozen=True)
class LagDesign:
    """Serie semanal de desfase de extracción y diseño de la prueba de discontinuidad."""

    lag: pl.DataFrame  # week, lag
    cutoff: int  # semana del reinicio del lote de extracción
    placebo: list[int]  # cortes placebo (primer lote, antes del reinicio)
    h: int = 8


def lag_design(lag: pl.DataFrame, dev_weeks: Sequence[int], ramp_start: float = 10) -> LagDesign:
    """Reinicio y placebos como en 02 §a: se busca el reinicio desde la primera semana con
    desfase ≥ ``ramp_start`` (las semanas 0–2 son el arranque de la serie)."""
    p0 = lag.filter(pl.col("lag") >= ramp_start)["week"].min()
    cutoff = tm.extraction_reset(lag, weeks=[w for w in dev_weeks if w >= p0])
    placebo = [w for w in dev_weeks if p0 <= w < cutoff - 1]
    return LagDesign(lag, cutoff, placebo)


def _batch_evidence(
    df: pl.DataFrame,
    feats: list[str],
    weeks: StabilityWeeks,
    week_col: str,
    target_col: str,
    psi_bins: int,
    sel: SelectionCfg,
    lag: LagDesign | None,
    seed: int,
) -> dict[str, pl.DataFrame]:
    gw = tm.orient_gini(tm.weekly_univariate_gini(df, feats, week_col, target_col), weeks.ref)
    out = {
        "gini": gw,
        "psi": tm.weekly_psi(df, feats, weeks.ref, week_col=week_col, n_bins=psi_bins),
        "avail": tm.availability_effect(
            df, feats, week_col, target_col, weeks.dev, sel.min_presence, sel.overlap_coverage
        ),
        "calendar": tm.calendar_trend(
            df, [c for c in feats if is_relative_time(c)], week_col, weeks.dev
        ),
    }
    if lag is not None:
        dev_gw = gw.filter(pl.col("week").is_in(weeks.dev))
        out["sens"] = tm.lag_sensitivity(gw, lag.lag, weeks=weeks.dev, seed=seed)
        out["reset"] = tm.reset_discontinuity(dev_gw, lag.cutoff, lag.placebo, h=lag.h)
    return out


def stability_report(
    read: Callable[[list[str]], pl.DataFrame],
    sources: Mapping[str, str],
    weeks: StabilityWeeks,
    stab: StabilityCfg,
    sel: SelectionCfg,
    week_col: str = "WEEK_NUM",
    target_col: str = "target",
    psi_bins: int = 10,
    lag: LagDesign | None = None,
    batch_size: int = 60,
    seed: int = 42,
    progress: Callable[[str], None] | None = None,
) -> pl.DataFrame:
    """Tabla de estabilidad (una fila por variable) con la evidencia para R1–R5 (ADR-006).

    ``read(cols)`` devuelve las semanas de desarrollo con ``week_col``, ``target_col`` y
    ``cols``; se llama una vez por lote de ``batch_size`` variables. ``sources``: variable →
    tabla de origen (las claves son las variables a evaluar).
    """
    feats = list(sources)
    parts: dict[str, list[pl.DataFrame]] = {}
    for i in range(0, len(feats), batch_size):
        batch = feats[i : i + batch_size]
        ev = _batch_evidence(
            read(batch), batch, weeks, week_col, target_col, psi_bins, sel, lag, seed
        )
        for k, v in ev.items():
            parts.setdefault(k, []).append(v)
        if progress:
            progress(f"{min(i + batch_size, len(feats))}/{len(feats)} variables")
    ev = {k: pl.concat(v, how="diagonal_relaxed") for k, v in parts.items()}

    lag_tests = None
    if lag is not None:
        lag_tests = tm.combine_lag_tests(
            {"strict": ev["sens"], "reset": ev["reset"]}, primary="strict", flag_tests=["reset"]
        )
    table = tm.feature_stability_table(
        ev["gini"],
        ev["psi"],
        lag_tests,
        weeks.eval,
        psi_review=stab.psi_review,
        psi_drop=stab.psi_drop,
        min_gini=stab.min_gini,
        max_relative_decay=stab.max_relative_decay,
        reference_weeks=weeks.ref,
        coverage_tol=stab.coverage_tol,
        last_weeks=stab.last_weeks,
        lag_action=stab.lag_suspect_action,
    ).with_columns(pl.col("feature").replace_strict(dict(sources), default="?").alias("source"))
    if lag is not None:
        table = table.join(
            ev["reset"].select("feature", "reset_jump", "reset_z"), on="feature", how="left"
        )
    table = table.join(ev["calendar"], on="feature", how="left").join(
        ev["avail"], on="feature", how="left"
    )
    for c in STABILITY_COLUMNS:  # sin prueba de desfase, las columnas existen vacías
        if c not in table.columns:
            table = table.with_columns(pl.lit(None).alias(c))
    return table.select(STABILITY_COLUMNS).sort("flag", "gini_mean", descending=[False, True])


def feature_sources(columns: Sequence[str], tables: Sequence[str]) -> dict[str, str]:
    """Variable agregada → tabla (lógica) de origen, por prefijo ``<tabla>_``.

    Se prueba primero el nombre más largo: ``credit_bureau_a_2_active_x`` es de
    ``credit_bureau_a_2_active``, no de ``credit_bureau_a_2``. Las que no casan se omiten.
    """
    ordered = sorted(tables, key=len, reverse=True)
    out = {}
    for c in columns:
        t = next((t for t in ordered if c.startswith(f"{t}_")), None)
        if t is not None:
            out[c] = t
    return out
