"""Informe semanal de monitorización del modelo (ADR-010).

Dos familias de señales, con su latencia real:

- **Drift (sin etiqueta, disponible al día siguiente):** PSI del score y CSI de las variables
  más importantes frente a la **ventana de referencia**: la de calibración (69–76), que es la
  primera puntuación del modelo final fuera de muestra. Las semanas de entrenamiento no sirven
  de referencia porque sus scores son *in-sample*.
- **Rendimiento y calibración (necesitan el impago observado, que llega con meses de retraso):**
  Gini semanal, O/E global y O/E por sexo y por tramo de edad.

Cada señal se clasifica en OK / WARNING / ALERT. Para el O/E se exige tamaño de efecto **y**
significación estadística, porque con ~200 impagos por semana (y ~25 en los menores de 25)
una desviación del 10 % es ruido la mitad de las veces:

- z = (O − E) / sqrt(Σ p(1 − p)), con varianza Poisson-binomial de los impagos esperados.
- ALERT si |O/E − 1| ≥ ``oe_alert`` y |z| ≥ ``z_alert``; WARNING con los umbrales de aviso.

La brecha por sexo se vigila como **cambio** respecto a la referencia, no como nivel: ya es
de 1,6× en la ventana de calibración y no se puede corregir con el sexo (ADR-009).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl

from credit_risk.evaluation.metrics import expected_calibration_error, gini
from credit_risk.monitoring.drift_report import status as psi_status
from credit_risk.monitoring.temporal import weekly_psi

ORDER = {"OK": 0, "WARNING": 1, "ALERT": 2, "n/a": -1}


@dataclass(frozen=True)
class Thresholds:
    psi_warning: float = 0.10
    psi_alert: float = 0.25
    gini_drop_warning: float = 0.05
    gini_drop_alert: float = 0.10
    oe_warning: float = 0.10
    oe_alert: float = 0.20
    z_warning: float = 2.0
    z_alert: float = 3.0
    min_expected: float = 10.0  # por debajo, el O/E del grupo no se evalúa ("n/a")


def worst(statuses: Sequence[str]) -> str:
    """Peor estado de una lista ("n/a" no cuenta salvo que no haya otro)."""
    valid = [s for s in statuses if s != "n/a"]
    return max(valid, key=ORDER.get) if valid else "n/a"


def oe_test(y: np.ndarray, pd_: np.ndarray) -> tuple[float, float, float, float]:
    """Observados, esperados, O/E y z del test de calibración global."""
    y, pd_ = np.asarray(y, dtype=float), np.asarray(pd_, dtype=float)
    o, e = y.sum(), pd_.sum()
    var = np.sum(pd_ * (1 - pd_))
    z = (o - e) / np.sqrt(var) if var > 0 else np.nan
    return float(o), float(e), float(o / e) if e > 0 else np.nan, float(z)


def oe_status(oe: float, z: float, expected: float, t: Thresholds) -> str:
    if not np.isfinite(oe) or expected < t.min_expected:
        return "n/a"
    dev = abs(oe - 1)
    if dev >= t.oe_alert and abs(z) >= t.z_alert:
        return "ALERT"
    if dev >= t.oe_warning and abs(z) >= t.z_warning:
        return "WARNING"
    return "OK"


def gini_status(value: float, reference: float, t: Thresholds) -> str:
    if not np.isfinite(value):
        return "n/a"
    drop = reference - value
    if drop >= t.gini_drop_alert:
        return "ALERT"
    if drop >= t.gini_drop_warning:
        return "WARNING"
    return "OK"


def gap_change(
    obs_a: float, exp_a: float, obs_b: float, exp_b: float, ref_log_ratio: float
) -> tuple[float, float]:
    """Brecha log(O/E_a / O/E_b) y su z de **aumento** frente a la referencia.

    Aumento = alejarse de 0 en la dirección de la brecha de referencia. La varianza del log
    del O/E se aproxima por 1/O (Poisson); se ignora la de E, que es determinista dado el
    modelo.
    """
    if min(obs_a, obs_b) <= 0 or min(exp_a, exp_b) <= 0:
        return np.nan, np.nan
    r = np.log((obs_a / exp_a) / (obs_b / exp_b))
    se = np.sqrt(1 / obs_a + 1 / obs_b)
    direction = np.sign(ref_log_ratio) or 1.0
    return float(r), float(direction * (r - ref_log_ratio) / se)


def z_status(z: float, t: Thresholds) -> str:
    if not np.isfinite(z):
        return "n/a"
    if z >= t.z_alert:
        return "ALERT"
    if z >= t.z_warning:
        return "WARNING"
    return "OK"


# --------------------------------------------------------------------------- drift
def drift_tables(
    df: pd.DataFrame,
    features: Sequence[str],
    reference_weeks: Sequence[int],
    week_col: str,
    score_col: str,
    t: Thresholds,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PSI del score y CSI de ``features`` por semana, con el binning único (ADR-007).

    Devuelve (resumen semanal, CSI largo). Solo usa variables y score: no necesita etiqueta.
    """
    cols = [week_col, score_col, *features]
    psi = weekly_psi(
        pl.from_pandas(df[cols]), [score_col, *features], reference_weeks, week_col, n_bins
    )
    psi = psi.to_pandas()
    psi["status"] = [psi_status(v, t.psi_warning, t.psi_alert) for v in psi["psi"]]
    score = psi[psi["feature"] == score_col].set_index("week")
    csi = psi[psi["feature"] != score_col].copy()
    weeks = sorted(set(df[week_col]) - set(reference_weeks))
    rows = []
    for w in weeks:
        c = csi[csi["week"] == w]
        top = c.loc[c["psi"].idxmax()] if len(c) else None
        rows.append(
            {
                "week": int(w),
                "score_psi": float(score.loc[w, "psi"]),
                "score_psi_status": score.loc[w, "status"],
                "csi_max": float(top["psi"]) if top is not None else np.nan,
                "csi_max_feature": top["feature"] if top is not None else None,
                "csi_n_warning": int((c["status"] == "WARNING").sum()),
                "csi_n_alert": int((c["status"] == "ALERT").sum()),
                "csi_status": worst(c["status"].tolist()) if len(c) else "n/a",
            }
        )
    return pd.DataFrame(rows), csi[csi["week"].isin(weeks)].reset_index(drop=True)


# --------------------------------------------------------------------------- rendimiento
def group_calibration(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    week_col: str,
    target_col: str,
    pd_col: str,
    t: Thresholds,
    reference_weeks: Sequence[int],
) -> pd.DataFrame:
    """O/E por semana y grupo (formato largo), con el estado del **cambio** del grupo.

    El nivel de un grupo ya conocido en la referencia (p. ej. O/E 0,72 en mujeres) no es una
    alarma nueva cada semana: está documentado en la model card. Lo que se vigila es que el
    grupo se descalibre **más que la cartera** respecto a su nivel de referencia. Los esperados
    se ajustan por el O/E de referencia del grupo y por el O/E global de la semana:

    ``q = p · OE_ref(grupo) · OE_global(semana)``, ``oe_rel = O / Σq`` y
    ``z = (O − Σq) / sqrt(Σ q(1 − q))``.
    """
    is_ref = df[week_col].isin(reference_weeks)
    global_oe = df.groupby(week_col)[target_col].sum() / df.groupby(week_col)[pd_col].sum()
    rows = []
    for col in group_cols:
        ref = df[is_ref].groupby(col, observed=True)
        oe_ref = ref[target_col].sum() / ref[pd_col].sum()
        for (w, g), part in df.groupby([week_col, col], observed=True):
            o, e, oe, _ = oe_test(part[target_col], part[pd_col])
            q = np.clip(part[pd_col].to_numpy() * oe_ref.get(g, 1.0) * global_oe[w], 0, 1)
            e_adj, var = q.sum(), np.sum(q * (1 - q))
            z = (o - e_adj) / np.sqrt(var) if var > 0 else np.nan
            oe_rel = o / e_adj if e_adj > 0 else np.nan
            rows.append(
                {
                    "week": int(w),
                    "group_col": col,
                    "group": str(g),
                    "n": len(part),
                    "observed": o,
                    "expected": e,
                    "oe": oe,
                    "oe_ref": float(oe_ref.get(g, np.nan)),
                    "oe_rel": oe_rel,
                    "z": z,
                    "status": oe_status(oe_rel, z, e_adj, t),
                }
            )
    return pd.DataFrame(rows)


def performance_tables(
    df: pd.DataFrame,
    reference_weeks: Sequence[int],
    week_col: str,
    target_col: str,
    score_col: str,
    pd_col: str,
    t: Thresholds,
    sex_col: str = "sex",
    age_col: str = "age_band",
    sex_pair: tuple[str, str] = ("M", "F"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gini, O/E global, ECE, O/E por sexo y edad y brecha por sexo; (resumen, grupos)."""
    ref = df[df[week_col].isin(reference_weeks)]
    ref_gini = gini(ref[target_col], ref[score_col])
    groups = group_calibration(
        df, [sex_col, age_col], week_col, target_col, pd_col, t, reference_weeks
    )
    a, b = sex_pair
    ref_sex = {
        g: oe_test(p[target_col], p[pd_col])[:2] for g, p in ref.groupby(sex_col, observed=True)
    }
    ref_log_ratio = np.log((ref_sex[a][0] / ref_sex[a][1]) / (ref_sex[b][0] / ref_sex[b][1]))
    rows = []
    for w, part in df[~df[week_col].isin(reference_weeks)].groupby(week_col):
        o, e, oe, z = oe_test(part[target_col], part[pd_col])
        g_w = gini(part[target_col], part[score_col])
        sex = groups[(groups["week"] == w) & (groups["group_col"] == sex_col)].set_index("group")
        age = groups[(groups["week"] == w) & (groups["group_col"] == age_col)]
        r, z_gap = gap_change(
            sex.loc[a, "observed"], sex.loc[a, "expected"],
            sex.loc[b, "observed"], sex.loc[b, "expected"],
            ref_log_ratio,
        )  # fmt: skip
        age_bad = (
            age.loc[(age["status"].map(ORDER) * 10 + (age["oe_rel"] - 1).abs()).idxmax()]
            if len(age)
            else None
        )
        rows.append(
            {
                "week": int(w),
                "n": len(part),
                "default_rate": float(part[target_col].mean()),
                "gini": g_w,
                "gini_ref": ref_gini,
                "gini_status": gini_status(g_w, ref_gini, t),
                "oe": oe,
                "oe_z": z,
                "oe_status": oe_status(oe, z, e, t),
                "ece": expected_calibration_error(
                    part[target_col].to_numpy(), part[pd_col].to_numpy()
                ),
                f"oe_{a}": float(sex.loc[a, "oe"]),
                f"oe_{b}": float(sex.loc[b, "oe"]),
                "sex_gap": float(np.exp(r)) if np.isfinite(r) else np.nan,
                "sex_gap_ref": float(np.exp(ref_log_ratio)),
                "sex_gap_z": z_gap,
                "sex_gap_status": z_status(z_gap, t),
                "sex_oe_status": worst(sex["status"].tolist()),
                "age_oe_status": worst(age["status"].tolist()),
                "age_worst_band": age_bad["group"] if age_bad is not None else None,
                "age_worst_oe": float(age_bad["oe"]) if age_bad is not None else np.nan,
                "age_worst_oe_rel": float(age_bad["oe_rel"]) if age_bad is not None else np.nan,
            }
        )
    return pd.DataFrame(rows), groups[~groups["week"].isin(reference_weeks)].reset_index(drop=True)


STATUS_COLS = [
    "score_psi_status",
    "csi_status",
    "gini_status",
    "oe_status",
    "sex_oe_status",
    "sex_gap_status",
    "age_oe_status",
]


def combine(drift: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    """Une drift y rendimiento por semana y añade el estado global (el peor)."""
    out = drift.merge(perf, on="week", how="outer").sort_values("week")
    cols = [c for c in STATUS_COLS if c in out]
    out["status"] = [worst(r) for r in out[cols].fillna("n/a").to_numpy().tolist()]
    return out.reset_index(drop=True)
