"""Restricciones de monotonía para el GBDT derivadas de la WoE monótona (semana 3).

La dirección de cada variable es la de su WoE monótona (``WoEBinner(monotonic=True)``):
+1 si al subir el valor sube la tasa de impago, −1 si baja. Solo se restringe una variable
cuando la tendencia es **clara**; el resto queda libre (0):

1. **Tendencia global:** Spearman ponderado (por casos) entre el orden de los tramos por
   cuantiles —antes de PAV, que fuerza la monotonía y la haría trivial— y su tasa de impago,
   con ``|ρ| ≥ min_rho``. Una U o una relación plana no pasan.
2. **Estable en el tiempo:** la pendiente tiene el mismo signo que la dirección global en cada
   uno de ``n_blocks`` bloques de semanas consecutivas. Una restricción que solo es cierta en
   parte del periodo es una hipótesis falsa que el modelo no puede corregir.

Por qué: una restricción bien puesta regulariza (menos sobreajuste a ruido local, más
estabilidad temporal) y hace el modelo explicable ("más días de mora, más riesgo"); una mal
puesta le cuesta poder. Se derivan **solo con las semanas del modelo final** (10–66): nunca
con la ventana de calibración ni con el OOT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.features.woe import WoEBinner


@dataclass(frozen=True)
class MonotoneEvidence:
    feature: str
    direction: int  # dirección de la WoE monótona (0: sin tramos suficientes)
    rho: float | None  # Spearman ponderado tramo ↔ tasa de impago (antes de PAV)
    n_bins: int
    block_signs: list[int]  # signo de la pendiente en cada bloque temporal
    constraint: int  # la que se aplica: direction si la tendencia es clara, si no 0
    reason: str


def _weighted_spearman(rate: np.ndarray, w: np.ndarray) -> float:
    """Correlación ponderada entre el orden del tramo y el rango de su tasa."""
    idx = np.arange(len(rate), dtype=float)
    rk = pd.Series(rate).rank().to_numpy()
    mi, mr = np.average(idx, weights=w), np.average(rk, weights=w)
    cov = np.average((idx - mi) * (rk - mr), weights=w)
    var = np.average((idx - mi) ** 2, weights=w) * np.average((rk - mr) ** 2, weights=w)
    return float(cov / np.sqrt(var)) if var > 0 else 0.0


def _slope_sign(bins: np.ndarray, y: np.ndarray, k: int) -> int:
    n = np.bincount(bins, minlength=k).astype(float)
    bad = np.bincount(bins, weights=y, minlength=k)
    ok = n > 0
    if ok.sum() < 2:
        return 0
    idx, rate, w = np.arange(k)[ok], bad[ok] / n[ok], n[ok]
    slope = np.sum(w * (idx - np.average(idx, weights=w)) * (rate - np.average(rate, weights=w)))
    return int(np.sign(slope))


def derive_monotone(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    week_col: str,
    max_bins: int = 10,
    min_bin_share: float = 0.05,
    min_rho: float = 0.8,
    n_blocks: int = 4,
) -> tuple[dict[str, int], list[MonotoneEvidence]]:
    """Vector de restricciones ``{feature: ±1}`` (solo las claras) y la evidencia de todas."""
    y = df[target_col].to_numpy(dtype=float)
    weeks = df[week_col].to_numpy()
    edges_w = np.quantile(weeks, np.linspace(0, 1, n_blocks + 1))
    block = np.clip(np.searchsorted(edges_w, weeks, side="right") - 1, 0, n_blocks - 1)
    mono = WoEBinner(max_bins=max_bins, min_bin_share=min_bin_share, monotonic=True)
    constraints, evidence = {}, []
    for f in features:
        x = df[f].astype(float)
        known = x.notna().to_numpy()
        xv, yk, bk = x.to_numpy()[known], y[known], block[known]
        uniq = np.unique(xv)
        if len(uniq) < 2:
            evidence.append(MonotoneEvidence(f, 0, None, len(uniq), [], 0, "sin_tramos"))
            continue
        if len(uniq) <= max_bins:
            # baja cardinalidad (binarias, recuentos): un tramo por valor. Los cuantiles
            # colapsarían una binaria con 80 % de ceros en un único tramo.
            k, bins = len(uniq), np.searchsorted(uniq, xv)
            direction = _slope_sign(bins, yk, k)
        else:
            # WoE monótona sobre los casos informados: el tramo nulo no tiene orden, y con
            # min_bin_share sobre el total una variable con 90 % de nulos colapsaría en un tramo
            xk = x[known]
            _, direction = mono._monotonic_edges(xk, pd.Series(yk, index=xk.index))
            edges = mono._quantile_edges(x)
            k, bins = len(edges) - 1, np.digitize(xv, edges[1:-1])
        if direction == 0 or k < 2:
            evidence.append(MonotoneEvidence(f, 0, None, k, [], 0, "sin_tramos"))
            continue
        n = np.bincount(bins, minlength=k).astype(float)
        rate = np.bincount(bins, weights=yk, minlength=k) / np.maximum(n, 1)
        ok = n > 0
        rho = _weighted_spearman(rate[ok], n[ok])
        signs = [_slope_sign(bins[bk == b], yk[bk == b], k) for b in range(n_blocks)]
        if abs(rho) < min_rho or np.sign(rho) != direction:
            why, c = "tendencia_debil", 0
        elif any(s != direction for s in signs):
            why, c = "cambia_en_el_tiempo", 0
        else:
            why, c = "clara", direction
        if c:
            constraints[f] = c
        evidence.append(MonotoneEvidence(f, direction, rho, int(ok.sum()), signs, c, why))
    return constraints, evidence
