"""Selección y limpieza de features antes del modelado (ADR-005 y ADR-006).

Reglas de selección, en orden de precedencia (la primera que descarta da el motivo):

- **R0** tiempo absoluto y atributos protegidos prohibidos: se descartan en la selección y
  ``select_model_features`` falla si llega alguno.
- **Overrides** manuales (``features.selection.overrides``): decisión explícita registrada.
- **R1** reloj encubierto: ``*_days`` cuya mediana semanal sigue al calendario y deriva.
- **R2** estabilidad (``reports/feature_stability.csv``): fuente que desaparece o deriva de
  los valores informados (``psi_value_mean`` ≥ ``psi_drop``, sin diluir por los nulos) →
  drop; sospecha de fuga → según ``stability.lag_suspect_action`` (por defecto review +
  ablación); el resto de ``review`` se conserva y se monitoriza.
- **R3** señal según el modelo: el scorecard exige Gini y signo estables; el GBDT tolera una
  variable sin señal univariante salvo que además tenga alguna alarma de estabilidad.
- **R4** disponibilidad: fuente que aparece a mitad del periodo → se entrena desde su
  aparición (``train_from_week``) si tiene señal y deja semanas suficientes, si no drop;
  cambio de cobertura → se acepta la ausencia como señal solo si su efecto se mantiene dentro
  de la semana.
- **R5** redundancia: de cada grupo con |Spearman| ≥ umbral se queda la de más Gini.
- **R6** el resultado es un artefacto versionado (``artifacts/features_{modo}_{modelo}.json``)
  que ``train.py`` consume sin recalcular nada.
- **R7** todos los umbrales en ``features.selection`` / ``features.stability``.

Todo se calcula con semanas de **desarrollo**: el OOT no participa en la selección.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl

from credit_risk.config import DataCfg, LeakageCfg, SelectionCfg, SplitCfg, StabilityCfg

ModelType = Literal["scorecard", "gbdt"]
MODEL_TYPES: tuple[str, ...] = ("scorecard", "gbdt")
FEATURE_LIST_VERSION = 1
# Motivos del informe de estabilidad que descartan siempre (R2)
HARD_DROP_REASONS = {
    "fuente_desaparece": "la fuente deja de informarse: no existirá en producción",
    "psi_mean": "deriva sostenida de los valores informados",
}
LEAK_REASON = "fuga?"
# Motivos de review que no descartan: se conserva la variable y se monitoriza
MONITOR_REASONS = ("psi_max", "psi_moderado", "pierde_poder")
# Alarmas de estabilidad que, sin señal univariante, descartan también en GBDT (R3)
STABILITY_ALARMS = (*MONITOR_REASONS, "cobertura", LEAK_REASON)
# Fuentes de diagnóstico del notebook 02 que no son features del pipeline
DIAGNOSTIC_SOURCES = ("control",)

# Identificadores y marcas de tiempo absolutas: nunca son features (ADR-005, punto i).
# WEEK_NUM/MONTH codifican el calendario de la muestra; en producción el modelo vería
# valores fuera del rango de entrenamiento y aprendería la deriva, no el riesgo.
NON_FEATURE_COLS = ("MONTH",)


class ForbiddenFeatureError(ValueError):
    """Una columna que no puede llegar al modelo ha sobrevivido al pipeline."""


def _is_date_like(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if s.dtype == object:
        first = s.dropna().head(1)
        return not first.empty and isinstance(first.iloc[0], dt.date)
    return False


def is_protected(feature: str, protected: Sequence[str]) -> bool:
    """La variable deriva de un atributo protegido (``person_1_sex_738L_nunique`` → sí)."""
    return any(re.search(rf"(^|_){re.escape(p)}(_|$)", feature) for p in protected)


def select_model_features(
    df: pd.DataFrame, data: DataCfg, leakage: LeakageCfg, protected: Sequence[str] = ()
) -> list[str]:
    """Columnas candidatas a feature, con un guard contra tiempo absoluto y atributos protegidos.

    Excluye id, target, semana, mes y fecha de decisión. Falla (en vez de excluir en
    silencio) si queda alguna fecha o algún año/mes en crudo: eso indica que la política
    anti-fuga no se ha aplicado y el resto del dataset tampoco es de fiar. También falla si
    llega una variable derivada de un atributo protegido (sexo, género).
    """
    excluded = {data.id_col, data.target_col, data.week_col, data.date_col, *NON_FEATURE_COLS}
    feats = [c for c in df.columns if c not in excluded]
    raw_ym = {c for pairs in leakage.year_month_dates.values() for p in pairs for c in p}
    bad = [c for c in feats if c in raw_ym or _is_date_like(df[c])]
    if bad:
        raise ForbiddenFeatureError(f"Fechas absolutas o años/meses en crudo como feature: {bad}")
    prot = [c for c in feats if is_protected(c, protected)]
    if prot:
        raise ForbiddenFeatureError(f"Atributos protegidos como feature: {prot}")
    return feats


def drop_sparse(df: pd.DataFrame, max_missing_rate: float) -> list[str]:
    """Columnas con más de ``max_missing_rate`` de nulos."""
    miss = df.isna().mean()
    return miss[miss > max_missing_rate].index.tolist()


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios de negocio. Ajusta los nombres a las columnas reales tras la EDA."""
    df = df.copy()
    pairs = {
        "annuity_to_income": ("annuity_780A", "maininc_215A"),
        "credit_to_income": ("credamount_770A", "maininc_215A"),
    }
    for name, (num, den) in pairs.items():
        if num in df and den in df:
            df[name] = df[num] / df[den].replace(0, pd.NA)
    return df


# --------------------------------------------------------------------------- R1–R7
@dataclass
class Decision:
    """Decisión sobre una variable, con la regla que la tomó y la evidencia que la sostiene."""

    feature: str
    source: str
    action: Literal["keep", "drop"]
    rule: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    window_from: int | None = None  # R4: la variable solo existe desde esta semana


@dataclass
class FeatureSelection:
    model_type: str
    leakage_mode: str
    decisions: list[Decision]
    meta: dict[str, Any] = field(default_factory=dict)
    # GBDT: {feature: ±1} solo para tendencias monótonas claras (features/monotone.py)
    monotone: dict[str, int] = field(default_factory=dict)
    monotone_evidence: list[dict[str, Any]] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return [d.feature for d in self.decisions if d.action == "keep"]

    @property
    def train_from_week(self) -> int:
        """Primera semana de entrenamiento: la aparición más tardía de las fuentes con ventana."""
        starts = [d.window_from for d in self.decisions if d.action == "keep" and d.window_from]
        return max(starts, default=self.meta.get("dev_weeks", [0])[0])

    def by_action(self, action: str) -> list[Decision]:
        return [d for d in self.decisions if d.action == action]


def min_window_weeks(split: SplitCfg, selection: SelectionCfg) -> int:
    """Semanas mínimas tras la aparición de una fuente para entrenar solo en esa ventana.

    Por defecto, las que necesita la validación temporal: ``n_folds`` bloques de validación,
    el embargo y al menos un bloque de entrenamiento en el primer fold.
    """
    if selection.min_window_weeks is not None:
        return selection.min_window_weeks
    return split.n_folds * split.valid_weeks + split.gap_weeks + split.valid_weeks


def _reasons(row: dict[str, Any]) -> list[str]:
    return [r for r in (row.get("reason") or "").split(",") if r]


def _num(row: dict[str, Any], col: str) -> float | None:
    v = row.get(col)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


_RELATIVE_TIME = re.compile(r"_(days|months)(_|$)")


def is_relative_time(feature: str) -> bool:
    """Fecha relativa a la decisión (``*_days``, ``*_months``) o un agregado suyo
    (``*_days_mean``, ``*_months_min_max``...): candidatas a reloj encubierto (R1)."""
    return bool(_RELATIVE_TIME.search(feature))


def is_calendar_proxy(row: dict[str, Any], sel: SelectionCfg) -> bool:
    """R1: días relativos cuya mediana semanal sigue al calendario y cuyos valores derivan.

    Las dos condiciones a la vez: una edad (``dateofbirth_*_days``) no tiene tendencia
    semanal; una antigüedad de cliente puede tenerla sin derivar lo bastante como para
    importar. Un reloj (días desde una campaña de fecha fija) cumple ambas.
    """
    if not is_relative_time(row["feature"]):
        return False
    rho, psi_value = _num(row, "calendar_rho"), _num(row, "psi_value_mean")
    return (
        rho is not None
        and abs(rho) >= sel.calendar_rho
        and psi_value is not None
        and psi_value >= sel.calendar_psi_value
    )


def availability_decision(
    row: dict[str, Any],
    sel: SelectionCfg,
    window_weeks: int,
    last_dev_week: int,
    min_gini: float = 0.01,
) -> tuple[Literal["keep", "drop"], str, int | None] | None:
    """R4. None si la variable no tiene problema de disponibilidad.

    Ni el scorecard (tramo WoE propio para el nulo) ni LightGBM (dirección por defecto de los
    nulos) pueden usar una variable sin usar también su ausencia: el indicador de
    disponibilidad es **implícito**. Por eso la pregunta es si esa ausencia es una señal del
    caso o del calendario:

    - **Fuente que aparece** a mitad del periodo (``appears``): antes de ``onset_week`` la
      ausencia es estructural y coincide con una época (p. ej. contractssum aparece en la
      semana 74, después de la caída post-COVID del impago). → se conserva y el modelo se
      entrena desde ``onset_week`` (tercer elemento devuelto) si deja ``window_weeks`` semanas
      de desarrollo **y** la variable tiene señal (Gini ≥ ``min_gini``: renunciar a semanas de
      entrenamiento solo compensa por una variable útil); si no, drop.
    - **Cambio de cobertura** (motivo ``cobertura``) sin aparición: se acepta solo si el
      efecto del indicador se mantiene **dentro de la semana** (Mantel-Haenszel en semanas
      donde coexisten casos con y sin fuente), con el mismo signo y al menos
      ``min_effect_retention`` del efecto marginal. Si el efecto marginal no es
      significativo, la ausencia es inocua.
    """
    appears = bool(row.get("appears"))
    coverage = "cobertura" in _reasons(row)
    if not appears and not coverage:
        return None
    if appears:
        onset = row.get("onset_week")
        available = last_dev_week - int(onset) + 1 if onset is not None else 0
        gini = _num(row, "gini_mean")
        if available < window_weeks:
            why = f"aparece en la semana {onset}: {available} sem. < {window_weeks} para ventana"
            return "drop", why, None
        if gini is None or gini < min_gini:
            why = f"aparece en la semana {onset} y no tiene señal: no compensa la ventana"
            return "drop", why, None
        why = f"ventana: aparece en la semana {onset}, se entrena desde ahí ({available} sem.)"
        return "keep", why, int(onset)
    overlap = int(row.get("overlap_weeks") or 0)
    if overlap < sel.min_overlap_weeks:
        why = f"cobertura: {overlap} semanas de solapamiento < {sel.min_overlap_weeks}"
        return "drop", why, None
    marg, marg_se = _num(row, "log_or_marginal"), _num(row, "log_or_marginal_se")
    within, within_se = _num(row, "log_or_within"), _num(row, "log_or_within_se")
    if marg is None or marg_se is None or abs(marg) < 1.96 * marg_se:
        return "keep", "cobertura: la ausencia no tiene efecto marginal significativo", None
    if within is None or within_se is None:
        return "drop", "cobertura: efecto dentro de semana no estimable", None
    same_sign = np.sign(within) == np.sign(marg)
    retention = within / marg
    significant = abs(within) >= 1.96 * within_se
    if same_sign and significant and retention >= sel.min_effect_retention:
        why = f"cobertura: el efecto se mantiene dentro de la semana ({retention:.0%})"
        return "keep", why, None
    return "drop", f"cobertura: la ausencia actúa como reloj (retención {retention:.0%})", None


EVIDENCE_COLS = (
    "gini_mean",
    "gini_pos_share",
    "psi_max",
    "psi_mean",
    "psi_value_mean",
    "coverage_ref",
    "coverage_last",
    "decay",
    "lag_corr",
    "reset_z",
    "calendar_rho",
    "onset_week",
    "overlap_weeks",
    "log_or_marginal",
    "log_or_within",
    "retention",
)


def stability_decisions(
    stability: pl.DataFrame,
    model_type: ModelType,
    sel: SelectionCfg,
    stab: StabilityCfg,
    window_weeks: int,
    last_dev_week: int,
) -> list[Decision]:
    """R1–R4 (y overrides) sobre el informe de estabilidad. R5 va aparte (necesita datos)."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type debe ser uno de {MODEL_TYPES}: {model_type}")
    out = []
    for row in stability.iter_rows(named=True):
        source = row.get("source") or "?"
        if source in DIAGNOSTIC_SOURCES:
            continue
        f, reasons = row["feature"], _reasons(row)
        ev = {c: row.get(c) for c in EVIDENCE_COLS if c in row}

        def decide(action: str, rule: str, why: str, f=f, source=source, ev=ev) -> Decision:
            return Decision(f, source, action, rule, why, ev)

        if is_protected(f, sel.protected_attributes):
            out.append(decide("drop", "R0", "atributo protegido: se mide su impacto, no es input"))
            continue
        if f in sel.overrides:
            o = sel.overrides[f]
            out.append(decide(o.action, "override", o.reason))
            continue
        if is_calendar_proxy(row, sel):
            why = f"reloj encubierto (ρ calendario {row['calendar_rho']:.2f})"
            out.append(decide("drop", "R1", why))
            continue
        hard = [HARD_DROP_REASONS[r] for r in reasons if r in HARD_DROP_REASONS]
        if LEAK_REASON in reasons and stab.lag_suspect_action == "drop":
            hard.insert(0, "sospecha de fuga por desfase")
        # Deriva de los valores informados, sin diluir por los nulos (PSI solo de valores)
        psi_value = _num(row, "psi_value_mean")
        if psi_value is not None and psi_value >= stab.psi_drop and "psi_mean" not in reasons:
            hard.append(f"deriva de los valores informados (PSI de valores {psi_value:.2f})")
        if hard:
            out.append(decide("drop", "R2", "; ".join(hard)))
            continue
        gini, pos = _num(row, "gini_mean"), _num(row, "gini_pos_share")
        if gini is None:
            why = "Gini no estimable (muy pocos casos informados): sin evidencia, no entra"
            out.append(decide("drop", "R3", why))
            continue
        no_signal = gini < stab.min_gini
        if model_type == "scorecard":
            if no_signal:
                out.append(decide("drop", "R3", f"scorecard: Gini medio < {stab.min_gini}"))
                continue
            if pos is not None and pos < sel.min_sign_stability:
                why = f"scorecard: signo inestable ({pos:.0%} semanas con Gini > 0)"
                out.append(decide("drop", "R3", why))
                continue
        else:
            alarms = [r for r in reasons if r in STABILITY_ALARMS]
            if no_signal and alarms:
                why = f"gbdt: sin señal univariante y con alarma ({', '.join(alarms)})"
                out.append(decide("drop", "R3", why))
                continue
        ablation = "; ablación de fuga en la semana 3" if LEAK_REASON in reasons else ""
        avail = availability_decision(row, sel, window_weeks, last_dev_week, stab.min_gini)
        if avail is not None:
            d = decide(avail[0], "R4", avail[1] + (ablation if avail[0] == "keep" else ""))
            d.window_from = avail[2]
            out.append(d)
            continue
        monitor = [r for r in reasons if r in (*MONITOR_REASONS, LEAK_REASON)]
        why = "estable"
        if monitor:
            why = f"review ({', '.join(monitor)}): se conserva y se monitoriza" + ablation
        out.append(decide("keep", "R2", why))
    return out


def spearman_matrix(df: pl.DataFrame, features: list[str], sample: int, seed: int) -> pd.DataFrame:
    """|Spearman| aproximado: rangos por columna y Pearson con pares completos."""
    sub = df.select(features)
    if sub.height > sample:
        sub = sub.sample(sample, seed=seed)
    ranks = sub.to_pandas().astype(float).rank()
    return ranks.corr(min_periods=1000).abs()


def redundancy_filter(
    decisions: list[Decision],
    corr: pd.DataFrame,
    threshold: float,
    psi_drop: float,
) -> list[Decision]:
    """R5: entre las conservadas, descarta las redundantes con una de más Gini.

    Orden de preferencia: primero las de ``psi_max`` < ``psi_drop`` (sin picos de deriva),
    después las demás; dentro de cada grupo, por Gini medio descendente y, a igualdad de Gini
    (duplicados exactos, p. ej. ``min`` y ``sum`` de una tabla con un registro por caso), por
    nombre: el resultado no depende del orden de las filas del informe. Se recorre en ese
    orden y una variable se descarta si su |Spearman| con alguna ya elegida es ≥ ``threshold``.
    """

    def key(d: Decision) -> tuple[int, float, str]:
        psi_max = d.evidence.get("psi_max")
        spiky = psi_max is not None and psi_max >= psi_drop
        return (int(spiky), -round(d.evidence.get("gini_mean") or 0.0, 9), d.feature)

    kept: list[str] = []
    out = {id(d): d for d in decisions}
    for d in sorted((d for d in decisions if d.action == "keep"), key=key):
        if d.feature not in corr.index:
            kept.append(d.feature)
            continue
        hits = corr.loc[d.feature, [k for k in kept if k in corr.columns]]
        hits = hits[hits >= threshold]
        if len(hits):
            rep = hits.idxmax()
            out[id(d)] = Decision(
                d.feature,
                d.source,
                "drop",
                "R5",
                f"redundante con {rep} (|ρ| {hits.max():.2f})",
                d.evidence,
            )
        else:
            kept.append(d.feature)
    return [out[id(d)] for d in decisions]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_stable_features(
    stability: pl.DataFrame,
    dev: pl.DataFrame | pl.LazyFrame | None,
    model_type: ModelType,
    sel: SelectionCfg,
    stab: StabilityCfg,
    split: SplitCfg,
    last_dev_week: int,
    leakage_mode: str = "strict",
    seed: int = 42,
) -> FeatureSelection:
    """R1–R5 sobre el informe de estabilidad y una muestra de desarrollo (para R5).

    ``dev``: tabla a nivel caso **solo con semanas de desarrollo**. Sin ``dev`` no se aplica R5.
    Con un LazyFrame solo se leen las supervivientes de R1–R4, en una submuestra sistemática
    de ``corr_sample`` filas (la tabla agregada entera no cabe en memoria).
    """
    window = min_window_weeks(split, sel)
    decisions = stability_decisions(stability, model_type, sel, stab, window, last_dev_week)
    if dev is not None:
        names = dev.collect_schema().names() if isinstance(dev, pl.LazyFrame) else dev.columns
        cand = [d.feature for d in decisions if d.action == "keep" and d.feature in names]
        if isinstance(dev, pl.LazyFrame):
            n = dev.select(pl.len()).collect().item()
            step = max(1, n // sel.corr_sample)
            dev = dev.select(cand).gather_every(step).collect(engine="streaming")
        corr = spearman_matrix(dev, cand, sel.corr_sample, seed)
        decisions = redundancy_filter(decisions, corr, sel.redundancy_corr, stab.psi_drop)
    meta = {
        "dev_weeks": [0, last_dev_week],
        "min_window_weeks": window,
        "selection": sel.model_dump(mode="json"),
        "stability": stab.model_dump(mode="json"),
        "redundancy_applied": dev is not None,
    }
    return FeatureSelection(model_type, leakage_mode, decisions, meta)


# --------------------------------------------------------------------------- R6: artefacto
def feature_list_path(artifacts_dir: str | Path, leakage_mode: str, model_type: str) -> Path:
    return Path(artifacts_dir) / f"features_{leakage_mode}_{model_type}.json"


def _jsonable(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def write_feature_list(
    selection: FeatureSelection, path: str | Path, provenance: dict[str, Any] | None = None
) -> Path:
    """Artefacto versionado: lista final, decisión y motivo por variable, umbrales y procedencia."""
    path = Path(path)
    payload = {
        "version": FEATURE_LIST_VERSION,
        "leakage_mode": selection.leakage_mode,
        "model_type": selection.model_type,
        "n_features": len(selection.features),
        "features": selection.features,
        # R4: el modelo se entrena desde aquí (fuentes que aparecen a mitad del periodo)
        "train_from_week": selection.train_from_week,
        # Vector de monotonía en el orden de ``features`` (0 = libre) y su evidencia
        "monotone_constraints": [selection.monotone.get(f, 0) for f in selection.features],
        "monotone_evidence": [
            {k: _jsonable(v) for k, v in e.items()} for e in selection.monotone_evidence
        ],
        "decisions": [
            {**asdict(d), "evidence": {k: _jsonable(v) for k, v in d.evidence.items()}}
            for d in selection.decisions
        ],
        "meta": selection.meta | (provenance or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def load_feature_list(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != FEATURE_LIST_VERSION:
        raise ValueError(f"Versión de lista de features no soportada: {payload.get('version')}")
    return payload


def resolve_model_features(candidates: list[str], feature_list: dict[str, Any]) -> list[str]:
    """Features del modelo = las del artefacto. Falla si alguna no está en los datos.

    Las columnas candidatas que el artefacto no cubre (p. ej. agregados de tablas depth aún
    sin informe de estabilidad) **no entran**: ninguna variable llega al modelo sin evidencia.
    """
    feats = feature_list["features"]
    missing = [f for f in feats if f not in candidates]
    if missing:
        raise ValueError(f"El artefacto de features cita columnas que no existen: {missing}")
    return feats
