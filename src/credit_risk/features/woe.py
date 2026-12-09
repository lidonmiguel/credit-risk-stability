"""Binning WoE / IV para la scorecard baseline.

WoE_bin = ln(%buenos_bin / %malos_bin)
IV      = Σ (%buenos_bin − %malos_bin) · WoE_bin
Valores NaN se tratan como un bin propio.

Con ``monotonic=True`` la WoE es monótona en el valor de la variable (requisito habitual de
una scorecard publicada: "más deuda vencida, más riesgo", sin dientes de sierra):

1. tramos por cuantiles (como sin monotonía);
2. los tramos con menos de ``min_bin_share`` de los casos se fusionan con su vecino menor;
3. *pool adjacent violators* (PAV) sobre la tasa de impago, en la dirección de la tendencia
   (pendiente ponderada de la tasa sobre el orden de los tramos): los tramos adyacentes que la
   violan se fusionan.

El tramo NaN queda siempre aparte y fuera de la monotonía (no tiene orden).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 0.5  # suavizado de Laplace para bins sin buenos o sin malos


def _merge_small(n: list[float], bad: list[float], bounds: list[float], min_n: float):
    """Fusiona tramos con menos de ``min_n`` casos con su vecino de menor tamaño.

    ``bounds``: límites interiores (len(n) - 1). Fusionar i con i+1 elimina ``bounds[i]``.
    """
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
        del n[hi], bad[hi], bounds[lo]
    return n, bad, bounds


def _pav(n: list[float], bad: list[float], bounds: list[float], increasing: bool):
    """Pool adjacent violators: fusiona tramos hasta que la tasa de impago sea monótona."""
    blocks: list[list] = []  # [n, bad, índice del último límite derecho]
    for k in range(len(n)):
        blocks.append([n[k], bad[k], k])
        while len(blocks) > 1:
            (n0, b0, _), (n1, b1, k1) = blocks[-2], blocks[-1]
            r0, r1 = b0 / n0, b1 / n1
            if (r1 < r0) if increasing else (r1 > r0):
                blocks[-2:] = [[n0 + n1, b0 + b1, k1]]
            else:
                break
    keep = [bounds[b[2]] for b in blocks[:-1]]
    return [b[0] for b in blocks], [b[1] for b in blocks], keep


@dataclass
class WoEBinner:
    max_bins: int = 10
    min_bin_share: float = 0.05
    monotonic: bool = False
    edges_: dict[str, np.ndarray] = field(default_factory=dict)
    woe_: dict[str, dict] = field(default_factory=dict)
    iv_: dict[str, float] = field(default_factory=dict)
    direction_: dict[str, int] = field(default_factory=dict)  # +1: más valor, más riesgo

    def _bin(self, x: pd.Series, edges: np.ndarray) -> pd.Series:
        b = pd.Series(np.digitize(x.to_numpy(), edges[1:-1]), index=x.index).astype("Int64")
        return b.mask(x.isna(), -1)

    def _quantile_edges(self, x: pd.Series) -> np.ndarray:
        qs = np.linspace(0, 1, self.max_bins + 1)
        edges = np.unique(np.nanquantile(x, qs)) if x.notna().any() else np.array([0.0, 1.0])
        edges[0], edges[-1] = -np.inf, np.inf
        return edges

    def _monotonic_edges(self, x: pd.Series, y: pd.Series) -> tuple[np.ndarray, int]:
        edges = self._quantile_edges(x)
        known = x.notna()
        if known.sum() == 0 or len(edges) <= 2:
            return edges, 0
        bins = np.digitize(x[known].to_numpy(), edges[1:-1])
        k = len(edges) - 1
        n = np.bincount(bins, minlength=k).astype(float)
        bad = np.bincount(bins, weights=y[known].to_numpy(), minlength=k).astype(float)
        # los tramos vacíos (posibles con masas puntuales) también se fusionan: mínimo 1 caso
        min_n = max(self.min_bin_share * len(x), 1.0)
        n_l, bad_l, bounds = _merge_small(list(n), list(bad), list(edges[1:-1]), min_n)
        if len(n_l) == 1:
            return np.array([-np.inf, np.inf]), 0
        rate = np.array(bad_l) / np.array(n_l)
        idx = np.arange(len(rate))
        w = np.array(n_l)
        slope = np.sum(
            w * (idx - np.average(idx, weights=w)) * (rate - np.average(rate, weights=w))
        )
        increasing = slope >= 0
        _, _, bounds = _pav(n_l, bad_l, bounds, increasing)
        return np.array([-np.inf, *bounds, np.inf]), 1 if increasing else -1

    def fit(self, X: pd.DataFrame, y: pd.Series) -> WoEBinner:
        y = pd.Series(np.asarray(y), index=X.index)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        for col in X.columns:
            x = X[col].astype(float)
            if self.monotonic:
                edges, self.direction_[col] = self._monotonic_edges(x, y)
            else:
                edges = self._quantile_edges(x)
            bins = self._bin(x, edges)
            stats = pd.DataFrame({"bin": bins, "y": y}).groupby("bin")["y"].agg(["count", "sum"])
            if not self.monotonic:  # sin monotonía: se descartan los tramos pequeños (legado)
                stats = (
                    stats[stats["count"] >= self.min_bin_share * len(x)].copy()
                    if len(stats) > 2
                    else stats
                )
            good = stats["count"] - stats["sum"]
            bad = stats["sum"]
            pct_good = (good + EPS) / (n_good + EPS * len(stats))
            pct_bad = (bad + EPS) / (n_bad + EPS * len(stats))
            woe = np.log(pct_good / pct_bad)
            self.edges_[col] = edges
            self.woe_[col] = woe.to_dict()
            self.iv_[col] = float(((pct_good - pct_bad) * woe).sum())
        return self

    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """WoE de ``columns`` (por defecto, todas las ajustadas) como ``woe_<col>``."""
        out = {}
        for col in self.edges_ if columns is None else columns:
            bins = self._bin(X[col].astype(float), self.edges_[col])
            out[f"woe_{col}"] = bins.map(self.woe_[col]).astype(float).fillna(0.0)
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
        """WoE monótona en los tramos con valor (el tramo NaN, -1, no cuenta)."""
        w = [v for k, v in sorted(self.woe_[col].items()) if k != -1]
        d = np.diff(w)
        return bool(np.all(d <= 1e-12) or np.all(d >= -1e-12))
