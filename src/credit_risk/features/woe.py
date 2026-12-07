"""Binning WoE / IV para la scorecard baseline.

WoE_bin = ln(%buenos_bin / %malos_bin)
IV      = Σ (%buenos_bin − %malos_bin) · WoE_bin
Valores NaN se tratan como un bin propio.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 0.5  # suavizado de Laplace para bins sin buenos o sin malos


@dataclass
class WoEBinner:
    max_bins: int = 10
    min_bin_share: float = 0.05
    edges_: dict[str, np.ndarray] = field(default_factory=dict)
    woe_: dict[str, dict] = field(default_factory=dict)
    iv_: dict[str, float] = field(default_factory=dict)

    def _bin(self, x: pd.Series, edges: np.ndarray) -> pd.Series:
        b = pd.Series(np.digitize(x.to_numpy(), edges[1:-1]), index=x.index).astype("Int64")
        return b.mask(x.isna(), -1)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> WoEBinner:
        y = pd.Series(np.asarray(y), index=X.index)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        for col in X.columns:
            x = X[col].astype(float)
            qs = np.linspace(0, 1, self.max_bins + 1)
            edges = np.unique(np.nanquantile(x, qs)) if x.notna().any() else np.array([0.0, 1.0])
            edges[0], edges[-1] = -np.inf, np.inf
            bins = self._bin(x, edges)
            stats = pd.DataFrame({"bin": bins, "y": y}).groupby("bin")["y"].agg(["count", "sum"])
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

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, edges in self.edges_.items():
            bins = self._bin(X[col].astype(float), edges)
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
