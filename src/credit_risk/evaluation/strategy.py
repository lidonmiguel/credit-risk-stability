"""Estrategia de decisión: cortes aprobar / revisar / denegar, bandas de score y swap-set.

- **Cortes:** se fijan sobre la PD calibrada en la **ventana de calibración** (69–76) para una
  tasa de aprobación objetivo (``strategy.approval_rate``) y una franja de revisión manual
  (``strategy.review_rate``). Se aplican sin tocarlos al OOT: la tasa de aprobación del OOT es
  un resultado, no un objetivo (si la población cambia, la tasa aprobada se mueve, como en
  producción).
- **Bandas de score:** puntos con la convención de scorecard (``pd_to_score``), en tramos de
  ``pdo`` puntos (cada banda duplica las odds buenos:malos).
- **Swap-set:** dos modelos con la misma tasa de aprobación; quién entra (aprobado por el
  nuevo, denegado por el actual) y quién sale, con su tasa de impago real. Un modelo mejor
  saca a más malos de los que mete.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.models.calibration import pd_to_score

DECISIONS = ("aprobar", "revisar", "denegar")


@dataclass(frozen=True)
class Cutoffs:
    approve_max_pd: float  # PD ≤ corte → aprobar
    decline_min_pd: float  # PD > corte → denegar; entre ambos, revisar

    def decide(self, pd_: np.ndarray) -> np.ndarray:
        pd_ = np.asarray(pd_, dtype=float)
        return np.where(
            pd_ <= self.approve_max_pd,
            "aprobar",
            np.where(pd_ > self.decline_min_pd, "denegar", "revisar"),
        )


def fit_cutoffs(pd_ref: np.ndarray, approval_rate: float, review_rate: float = 0.0) -> Cutoffs:
    """Cortes de PD que aprueban ``approval_rate`` y mandan a revisión ``review_rate`` de la
    población de referencia (la de menor PD se aprueba)."""
    if not 0 < approval_rate < 1 or approval_rate + review_rate > 1:
        raise ValueError("tasas de aprobación/revisión fuera de rango")
    pd_ref = np.asarray(pd_ref, dtype=float)
    approve = float(np.quantile(pd_ref, approval_rate))
    decline = float(np.quantile(pd_ref, approval_rate + review_rate)) if review_rate else approve
    return Cutoffs(approve, decline)


def decision_summary(y: np.ndarray, decision: np.ndarray) -> pd.DataFrame:
    """Por decisión: casos, cuota y tasa de impago real."""
    df = pd.DataFrame({"y": np.asarray(y), "decision": np.asarray(decision)})
    out = df.groupby("decision")["y"].agg(n="size", default_rate="mean").reindex(DECISIONS)
    out["share"] = out["n"] / out["n"].sum()
    return out[["n", "share", "default_rate"]].reset_index()


def band_table(
    y: np.ndarray,
    pd_: np.ndarray,
    cutoffs: Cutoffs,
    base_score: float = 600,
    base_odds: float = 50,
    pdo: float = 20,
) -> pd.DataFrame:
    """Bandas de ``pdo`` puntos: casos, tasa de impago, PD media, decisión y acumulados.

    Los acumulados van de la mejor banda (más puntos) hacia abajo: "si aprobamos hasta esta
    banda, aprobamos tal % con tal tasa de impago".
    """
    score = pd_to_score(pd_, base_score, base_odds, pdo)
    lo = np.floor(score.min() / pdo) * pdo
    edges = np.arange(lo, score.max() + pdo, pdo)
    band = pd.cut(score, edges, right=False)
    df = pd.DataFrame(
        {"band": band, "y": np.asarray(y), "pd": np.asarray(pd_), "dec": cutoffs.decide(pd_)}
    )
    out = df.groupby("band", observed=True).agg(
        n=("y", "size"), defaults=("y", "sum"), mean_pd=("pd", "mean")
    )
    out["default_rate"] = out["defaults"] / out["n"]
    for d in DECISIONS:
        out[f"pct_{d}"] = df.groupby("band", observed=True)["dec"].apply(
            lambda s, d=d: (s == d).mean()
        )
    out = out.iloc[::-1]  # de la mejor banda a la peor
    out["cum_approval_rate"] = out["n"].cumsum() / out["n"].sum()
    out["cum_default_rate"] = out["defaults"].cumsum() / out["n"].cumsum()
    return out.reset_index().assign(band=lambda d: d["band"].astype(str))


def swap_set(y: np.ndarray, approve_new: np.ndarray, approve_old: np.ndarray) -> pd.DataFrame:
    """Tabla 2×2 de aprobaciones de dos modelos con su tasa de impago real."""
    y = np.asarray(y)
    a, b = np.asarray(approve_new, bool), np.asarray(approve_old, bool)
    cells = {
        "ambos aprueban": a & b,
        "entra (solo el nuevo aprueba)": a & ~b,
        "sale (solo el actual aprueba)": ~a & b,
        "ambos deniegan": ~a & ~b,
    }
    rows = [
        {"grupo": k, "n": int(m.sum()), "share": float(m.mean()),
         "default_rate": float(y[m].mean()) if m.any() else np.nan}
        for k, m in cells.items()
    ]  # fmt: skip
    return pd.DataFrame(rows)
