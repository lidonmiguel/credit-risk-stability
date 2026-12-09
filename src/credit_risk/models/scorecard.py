"""Scorecard clásica: WoE + regresión logística. Baseline interpretable."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk.features.woe import WoEBinner


@dataclass
class Scorecard:
    max_bins: int = 10
    min_bin_share: float = 0.05
    min_iv: float = 0.02
    max_features: int = 25
    C: float = 0.1
    binner_: WoEBinner | None = None
    features_: list[str] = field(default_factory=list)
    model_: LogisticRegression | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Scorecard:
        self.binner_ = WoEBinner(self.max_bins, self.min_bin_share).fit(X, y)
        iv = self.binner_.iv_table()
        self.features_ = iv.loc[iv["iv"] >= self.min_iv, "feature"].head(self.max_features).tolist()
        Xw = self.binner_.transform(X)[[f"woe_{c}" for c in self.features_]]
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(Xw, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.binner_ is not None and self.model_ is not None, "Modelo no entrenado"
        Xw = self.binner_.transform(X)[[f"woe_{c}" for c in self.features_]]
        return self.model_.predict_proba(Xw)[:, 1]

    def coefficients(self) -> pd.DataFrame:
        assert self.model_ is not None
        return pd.DataFrame({"feature": self.features_, "coef": self.model_.coef_[0]})
