"""Informe de drift semanal: PSI del score + CSI de las variables más importantes.

Simula lo que haría un equipo de *model monitoring*: comparar cada semana contra la
ventana de desarrollo y clasificar el estado en OK / WARNING / ALERT.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from credit_risk.evaluation.metrics import weekly_gini
from credit_risk.evaluation.stability import psi


def status(value: float, warning: float, alert: float) -> str:
    if value >= alert:
        return "ALERT"
    if value >= warning:
        return "WARNING"
    return "OK"


def weekly_drift_report(
    scored: pd.DataFrame,
    reference_weeks: list[int],
    features: list[str],
    week_col: str = "WEEK_NUM",
    target_col: str = "target",
    score_col: str = "score",
    n_bins: int = 10,
    warning: float = 0.10,
    alert: float = 0.25,
) -> pd.DataFrame:
    ref = scored[scored[week_col].isin(reference_weeks)]
    gini_w = weekly_gini(scored, week_col, target_col, score_col) if target_col in scored else None
    rows = []
    for week, g in scored.groupby(week_col):
        score_psi = psi(ref[score_col].to_numpy(), g[score_col].to_numpy(), n_bins)
        feat_psi = {f: psi(ref[f].to_numpy(), g[f].to_numpy(), n_bins) for f in features}
        worst = max(feat_psi, key=feat_psi.get) if feat_psi else None
        rows.append(
            {
                week_col: week,
                "n": len(g),
                "score_psi": score_psi,
                "score_status": status(score_psi, warning, alert),
                "worst_feature": worst,
                "worst_feature_psi": feat_psi.get(worst, float("nan")) if worst else float("nan"),
                "gini": gini_w.get(week, float("nan")) if gini_w is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def save_report(report: pd.DataFrame, out_dir: str | Path) -> Path:
    out = Path(out_dir) / "drift_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    return out
