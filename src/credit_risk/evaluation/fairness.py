"""Análisis de equidad por grupos (edad, género, tipo de ingresos…).

Ojo: en crédito, las variables protegidas no deben usarse como *input* del modelo,
pero sí conviene medir el impacto del modelo sobre ellas.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score


def group_report(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "target",
    prob_col: str = "pd",
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Métricas por grupo: tasa de aprobación, TPR/FPR, AUC y PD media vs. tasa real."""
    rows = []
    for grp, g in df.groupby(group_col):
        approved = g[prob_col] < threshold
        bad = g[target_col] == 1
        rows.append(
            {
                group_col: grp,
                "n": len(g),
                "approval_rate": approved.mean(),
                "bad_rate": bad.mean(),
                "mean_pd": g[prob_col].mean(),
                # Malos aprobados / total malos (riesgo asumido)
                "bad_approved_rate": (approved & bad).sum() / max(bad.sum(), 1),
                # Buenos rechazados / total buenos (oportunidad perdida)
                "good_rejected_rate": (~approved & ~bad).sum() / max((~bad).sum(), 1),
                "auc": roc_auc_score(g[target_col], g[prob_col])
                if g[target_col].nunique() > 1
                else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    ref = out.loc[out["approval_rate"].idxmax(), "approval_rate"]
    # Adverse Impact Ratio: regla de los 4/5
    out["adverse_impact_ratio"] = out["approval_rate"] / ref
    return out
