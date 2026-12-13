"""Binning WoE / IV para la scorecard baseline.

WoE_bin = ln(%buenos_bin / %malos_bin)
IV      = Σ (%buenos_bin − %malos_bin) · WoE_bin
Los valores NaN se tratan como un tramo propio.

Los tramos de partida son los de ``features.binning.fit_bins``, **los mismos que el PSI**:
masas puntuales (≥ 1/``max_bins`` de los casos informados) con tramo propio, cuantiles en el
resto y un tramo por valor con baja cardinalidad. Se recorren en orden de valor.

Con ``monotonic=True`` la WoE es monótona en el valor de la variable (requisito habitual de
una scorecard publicada: "más deuda vencida, más riesgo", sin dientes de sierra):

1. los tramos con menos de ``min_bin_share`` de los casos se fusionan con su vecino menor;
2. *pool adjacent violators* (PAV) sobre la tasa de impago, en la dirección de la tendencia
   (pendiente ponderada de la tasa sobre el orden de los tramos): los tramos adyacentes que la
   violan se fusionan.

Sin monotonía (legado) los tramos pequeños se descartan (WoE 0 en ``transform``).

El tramo NaN queda siempre aparte y fuera de la monotonía (no tiene orden).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credit_risk.features.binning import Bins, fit_bins

EPS = 0.5  # suavizado de Laplace para tramos sin buenos o sin malos
NAN_GROUP = -1


def _merge_small(n: list[float], bad: list[float], groups: list[list[int]], min_n: float):
    """Fusiona grupos con menos de ``min_n`` casos con su vecino de menor tamaño."""
    while len(n) > 1 and min(n) < min_n:
        i = int(np.argmin(n))
        if i == 0:
            j = 1
        elif i == len(n) - 1:
            j = i - 1
        else:
            j = i - 1 if n[i - 1] <= n[i + 1] else i + 1
        lo, hi = min(i, j), max(i, j)
        n[lo] += n[hi]
        bad[lo] += bad[hi]
        groups[lo] += groups[hi]
        del n[hi], bad[hi], groups[hi]
    return n, bad, groups


def _pav(n: list[float], bad: list[float], groups: list[list[int]], increasing: bool):
    """Pool adjacent violators: fusiona grupos hasta que la tasa de impago sea monótona."""
    blocks: list[list] = []  # [n, bad, tramos]
    for k in range(len(n)):
        blocks.append([n[k], bad[k], list(groups[k])])
        while len(blocks) > 1:
            (n0, b0, g0), (n1, b1, g1) = blocks[-2], blocks[-1]
            r0, r1 = b0 / n0, b1 / n1
            if (r1 < r0) if increasing else (r1 > r0):
                blocks[-2:] = [[n0 + n1, b0 + b1, g0 + g1]]
            else:
                break
    return [b[0] for b in blocks], [b[1] for b in blocks], [b[2] for b in blocks]


def woe_direction(n: list[float], bad: list[float]) -> int:
    """Signo de la pendiente ponderada de la tasa de impago sobre el orden de los grupos."""
    w, rate = np.array(n), np.array(bad) / np.array(n)
    idx = np.arange(len(rate))
    slope = np.sum(w * (idx - np.average(idx, weights=w)) * (rate - np.average(rate, weights=w)))
    return 1 if slope >= 0 else -1


@dataclass
class WoEBinner:
    max_bins: int = 10
    min_bin_share: float = 0.05
    monotonic: bool = False
    bins_: dict[str, Bins] = field(default_factory=dict)
    group_: dict[str, np.ndarray] = field(default_factory=dict)  # tramo → grupo (−2: descartado)
    woe_: dict[str, dict] = field(default_factory=dict)  # grupo (en orden de valor; −1 = NaN)
    iv_: dict[str, float] = field(default_factory=dict)
    direction_: dict[str, int] = field(default_factory=dict)  # +1: más valor, más riesgo

    def _groups(self, n_bin: np.ndarray, bad_bin: np.ndarray, order: np.ndarray, n_all: int):
        """Grupos de tramos (en orden de valor) y la dirección de la WoE."""
        n = [float(n_bin[b]) for b in order]
        bad = [float(bad_bin[b]) for b in order]
        groups = [[int(b)] for b in order]
        if not self.monotonic:
            keep = [k for k in range(len(n)) if n[k] > 0]
            if len(keep) > 2:  # legado: se descartan los tramos pequeños
                keep = [k for k in keep if n[k] >= self.min_bin_share * n_all]
            return [n[k] for k in keep], [bad[k] for k in keep], [groups[k] for k in keep], 0
        # los tramos vacíos (p. ej. "otro valor") también se fusionan: mínimo 1 caso
        min_n = max(self.min_bin_share * n_all, 1.0)
        n, bad, groups = _merge_small(n, bad, groups, min_n)
        if len(n) == 1:
            return n, bad, groups, 0
        increasing = woe_direction(n, bad) == 1
        n, bad, groups = _pav(n, bad, groups, increasing)
        return n, bad, groups, 1 if increasing else -1

    def fit(self, X: pd.DataFrame, y: pd.Series) -> WoEBinner:
        y = np.asarray(y, dtype=float)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            bins = fit_bins(x, self.max_bins)
            idx = bins.assign(x)
            known = idx < bins.n_value
            n_bin = np.bincount(idx[known], minlength=bins.n_value).astype(float)
            bad_bin = np.bincount(idx[known], weights=y[known], minlength=bins.n_value)
            n_g, bad_g, groups, direction = self._groups(n_bin, bad_bin, bins.order(), len(x))
            if self.monotonic:
                self.direction_[col] = direction
            group = np.full(bins.n_value, -2, dtype=np.int64)
            for g, members in enumerate(groups):
                group[members] = g
            stats = list(zip(range(len(n_g)), n_g, bad_g, strict=True))
            if (~known).any():
                stats.append((NAN_GROUP, float((~known).sum()), float(y[~known].sum())))
            k = len(stats)
            woe, iv = {}, 0.0
            for g, n, b in stats:
                pct_good = (n - b + EPS) / (n_good + EPS * k)
                pct_bad = (b + EPS) / (n_bad + EPS * k)
                woe[g] = float(np.log(pct_good / pct_bad))
                iv += (pct_good - pct_bad) * woe[g]
            self.bins_[col], self.group_[col] = bins, group
            self.woe_[col], self.iv_[col] = woe, float(iv)
        return self

    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """WoE de ``columns`` (por defecto, todas las ajustadas) como ``woe_<col>``.

        Nulos sin tramo NaN en el ajuste y tramos descartados: WoE 0 (riesgo medio).
        """
        out = {}
        for col in self.bins_ if columns is None else columns:
            bins, group, woe = self.bins_[col], self.group_[col], self.woe_[col]
            idx = bins.assign(X[col].to_numpy(dtype=float))
            g = np.where(idx < bins.n_value, group[np.minimum(idx, bins.n_value - 1)], NAN_GROUP)
            out[f"woe_{col}"] = pd.Series(g, index=X.index).map(woe).astype(float).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def iv_table(self) -> pd.DataFrame:
        return (
            pd.Series(self.iv_, name="iv")
            .rename_axis("feature")
            .sort_values(ascending=False)
            .reset_index()
        )

    def is_monotonic(self, col: str) -> bool:
        """WoE monótona en los grupos con valor (el grupo NaN, −1, no cuenta)."""
        w = [v for k, v in sorted(self.woe_[col].items()) if k != NAN_GROUP]
        d = np.diff(w)
        return bool(np.all(d <= 1e-12) or np.all(d >= -1e-12))
