"""Métricas de discriminación, estabilidad y calibración."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SLOPE_PENALTY = 88.0
RESID_PENALTY = 0.5


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Gini = 2·AUC − 1."""
    return float(2 * roc_auc_score(y_true, y_score) - 1)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Estadístico Kolmogorov–Smirnov entre buenos y malos."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def weekly_gini(
    df: pd.DataFrame,
    week_col: str = "WEEK_NUM",
    target_col: str = "target",
    score_col: str = "score",
) -> pd.Series:
    """Gini por semana. Las semanas con una sola clase se omiten."""
    out = {}
    for week, g in df.groupby(week_col):
        if g[target_col].nunique() < 2:
            continue
        out[week] = gini(g[target_col].to_numpy(), g[score_col].to_numpy())
    return pd.Series(out, name="gini").sort_index()


def gini_stability(
    df: pd.DataFrame,
    week_col: str = "WEEK_NUM",
    target_col: str = "target",
    score_col: str = "score",
    return_components: bool = False,
) -> float | dict[str, float]:
    """Métrica oficial de la competición.

    stability = mean(gini_w) + 88 · min(0, a) − 0.5 · std(residuos)
    donde ``a`` es la pendiente de la regresión lineal de gini_w sobre la semana.
    """
    g = weekly_gini(df, week_col, target_col, score_col)
    x = np.arange(len(g), dtype=float)
    y = g.to_numpy()
    a, b = np.polyfit(x, y, deg=1)
    resid = y - (a * x + b)
    score = float(np.mean(y) + SLOPE_PENALTY * min(0.0, a) - RESID_PENALTY * np.std(resid))
    if return_components:
        return {
            "stability": score,
            "mean_gini": float(np.mean(y)),
            "slope": float(a),
            "resid_std": float(np.std(resid)),
            "n_weeks": int(len(g)),
        }
    return score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE con bins por cuantiles (más robusto con PDs muy concentradas cerca de 0)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, y_prob, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def wilson_interval(
    k: np.ndarray | float, n: np.ndarray | float, z: float = 1.96
) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de Wilson para una proporción k/n (95 % con z = 1.96).

    Preferible al intervalo normal con tasas bajas (impago ~3 %) o n pequeños: nunca se sale
    de [0, 1] y no colapsa a anchura cero cuando k = 0.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


# --------------------------------------------------------------------------- calibración
def hosmer_lemeshow(y_true: np.ndarray, y_prob: np.ndarray, groups: int = 10) -> dict:
    """Test de Hosmer–Lemeshow con ``groups`` cuantiles de PD (gl = groups − 2).

    Con muestras grandes rechaza desviaciones pequeñas: se reporta junto al O/E por banda,
    que dice *cuánto* se desvía, no solo *si* se desvía.
    """
    from scipy.stats import chi2

    df = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_prob, float)})
    df["g"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False)
    agg = df.groupby("g").agg(n=("y", "size"), o=("y", "sum"), e=("p", "sum"))
    pbar = agg["e"] / agg["n"]
    stat = float((((agg["o"] - agg["e"]) ** 2) / (agg["n"] * pbar * (1 - pbar))).sum())
    dof = groups - 2
    return {"statistic": stat, "dof": dof, "p_value": float(chi2.sf(stat, dof))}


def band_calibration(y_true: np.ndarray, y_prob: np.ndarray, band: np.ndarray) -> pd.DataFrame:
    """Por banda de rating: n, impagos observados y esperados, O/E, z y p-valor bilateral.

    z = (O − E) / sqrt(Σ p(1 − p)): binomial con PD heterogénea (aprox. normal), el mismo test
    que el O/E de la monitorización semanal.
    """
    from scipy.stats import norm

    df = pd.DataFrame(
        {"band": np.asarray(band), "y": np.asarray(y_true, float), "p": np.asarray(y_prob, float)}
    )
    df["v"] = df["p"] * (1 - df["p"])
    out = df.groupby("band", observed=True).agg(
        n=("y", "size"), observed=("y", "sum"), expected=("p", "sum"), var=("v", "sum")
    )
    out["default_rate"] = out["observed"] / out["n"]
    out["mean_pd"] = out["expected"] / out["n"]
    out["oe"] = out["observed"] / out["expected"]
    out["z"] = (out["observed"] - out["expected"]) / np.sqrt(out["var"])
    out["p_value"] = 2 * norm.sf(out["z"].abs())
    return out.drop(columns="var").reset_index()
