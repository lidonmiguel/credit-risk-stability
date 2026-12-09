"""Scorecard clásica: WoE + regresión logística. Baseline interpretable.

Con la configuración de publicación (``monotonic``, ``max_corr``, ``max_vif``,
``enforce_sign``), la selección sigue el orden habitual de una scorecard regulada:

1. **WoE** por variable (monótona si ``monotonic``) e IV ≥ ``min_iv``.
2. **Correlación entre WoE** (Pearson sobre las WoE): recorriendo por IV descendente, se
   descarta una variable si |ρ| > ``max_corr`` con alguna ya aceptada (gana la de mayor IV).
3. **VIF** < ``max_vif``: se elimina iterativamente la de mayor VIF.
4. **Stepwise forward por IV**: una candidata entra solo si (a) mejora la verosimilitud
   (estadístico LR ≥ ``min_lr_stat``) y (b) **todos** los coeficientes del modelo resultante
   tienen el signo esperado. Con WoE = ln(%buenos/%malos), más WoE es menos riesgo: el
   coeficiente de P(impago) debe ser **negativo**. Una variable que invierte el signo de otra
   (o el suyo) por colinealidad se rechaza.

Sin esas opciones se comporta como la versión anterior (las ``max_features`` de mayor IV), que
se conserva para medir el coste de las restricciones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk.features.woe import WoEBinner

LR_CHI2_95 = 3.841  # χ²(1) al 95 %


def vif(X: pd.DataFrame) -> pd.Series:
    """Factor de inflación de la varianza: diagonal de la inversa de la matriz de correlación."""
    if X.shape[1] < 2:
        return pd.Series(1.0, index=X.columns)
    corr = np.corrcoef(X.to_numpy(), rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=X.columns)


@dataclass
class Scorecard:
    max_bins: int = 10
    min_bin_share: float = 0.05
    min_iv: float = 0.02
    max_features: int = 25
    C: float = 0.1
    monotonic: bool = False
    max_corr: float | None = None
    max_vif: float | None = None
    enforce_sign: bool = False
    min_lr_stat: float = LR_CHI2_95
    sample: int | None = 300_000  # filas para correlación y VIF (estadísticos estables)
    seed: int = 42
    binner_: WoEBinner | None = None
    features_: list[str] = field(default_factory=list)
    model_: LogisticRegression | None = None
    selection_: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ selección
    def _log(self, feature: str, step: str, reason: str, **kw) -> None:
        entry = {"feature": feature, "step": step, "reason": reason, "selected": False}
        self.selection_.append(entry | kw)

    def _fit_lr(self, Xw: pd.DataFrame, y: pd.Series) -> tuple[LogisticRegression, float]:
        m = LogisticRegression(C=self.C, max_iter=1000).fit(Xw, y)
        p = np.clip(m.predict_proba(Xw)[:, 1], 1e-12, 1 - 1e-12)
        yv = np.asarray(y)
        loglik = float(np.sum(yv * np.log(p) + (1 - yv) * np.log(1 - p)))
        return m, loglik

    def _correlation_filter(self, W: pd.DataFrame, order: list[str]) -> list[str]:
        corr = W[[f"woe_{c}" for c in order]].corr().abs()
        kept: list[str] = []
        for c in order:
            clash = [k for k in kept if corr.loc[f"woe_{c}", f"woe_{k}"] > self.max_corr]
            if clash:
                rho = corr.loc[f"woe_{c}", f"woe_{clash[0]}"]
                self._log(c, "corr", f"|ρ| {rho:.2f} > {self.max_corr} con {clash[0]}")
            else:
                kept.append(c)
        return kept

    def _vif_filter(self, W: pd.DataFrame, cols: list[str]) -> list[str]:
        cols = list(cols)
        while len(cols) > 1:
            v = vif(W[[f"woe_{c}" for c in cols]])
            worst = v.idxmax()
            if v[worst] < self.max_vif:
                break
            c = worst.removeprefix("woe_")
            self._log(c, "vif", f"VIF {v[worst]:.1f} ≥ {self.max_vif}")
            cols.remove(c)
        return cols

    def _stepwise(self, Xw: pd.DataFrame, y: pd.Series, order: list[str]) -> list[str]:
        """Forward por IV: entra si mejora la verosimilitud y no invierte ningún signo."""
        selected: list[str] = []
        loglik = float(np.sum(np.where(np.asarray(y) == 1, np.log(y.mean()), np.log(1 - y.mean()))))
        for c in order:
            if len(selected) >= self.max_features:
                self._log(c, "stepwise", f"tope de {self.max_features} variables")
                continue
            cand = selected + [c]
            m, ll = self._fit_lr(Xw[[f"woe_{x}" for x in cand]], y)
            lr = 2 * (ll - loglik)
            wrong = [x for x, b in zip(cand, m.coef_[0], strict=True) if b >= 0]
            if wrong:
                self._log(c, "stepwise", f"invierte el signo de {', '.join(wrong)}")
            elif lr < self.min_lr_stat:
                self._log(c, "stepwise", f"no mejora la verosimilitud (LR {lr:.1f})")
            else:
                selected, loglik = cand, ll
                self._log(c, "stepwise", f"entra (LR {lr:.1f})", selected=True)
        return selected

    # ------------------------------------------------------------------ API
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Scorecard:
        y = pd.Series(np.asarray(y), index=X.index)
        self.selection_ = []
        self.binner_ = WoEBinner(self.max_bins, self.min_bin_share, self.monotonic).fit(X, y)
        iv = self.binner_.iv_table()
        order = iv.loc[iv["iv"] >= self.min_iv, "feature"].tolist()
        for c in iv.loc[iv["iv"] < self.min_iv, "feature"]:
            self._log(c, "iv", f"IV < {self.min_iv}")
        constrained = self.max_corr is not None or self.max_vif is not None or self.enforce_sign
        if not constrained:
            self.features_ = order[: self.max_features]
        else:
            W = self.binner_.transform(X, order)
            S = (
                W.sample(self.sample, random_state=self.seed)
                if self.sample and len(W) > self.sample
                else W
            )
            if self.max_corr is not None:
                order = self._correlation_filter(S, order)
            if self.max_vif is not None:
                order = self._vif_filter(S, order)
            if self.enforce_sign:
                order = self._stepwise(W, y, order)
            self.features_ = order[: self.max_features]
        Xw = self.binner_.transform(X, self.features_)
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(Xw, y)
        if self.enforce_sign and np.any(self.model_.coef_[0] >= 0):
            raise AssertionError("scorecard con signos contraintuitivos tras el stepwise")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.binner_ is not None and self.model_ is not None, "Modelo no entrenado"
        return self.model_.predict_proba(self.binner_.transform(X, self.features_))[:, 1]

    def coefficients(self) -> pd.DataFrame:
        assert self.model_ is not None and self.binner_ is not None
        return pd.DataFrame(
            {
                "feature": self.features_,
                "coef": self.model_.coef_[0],
                "iv": [self.binner_.iv_[c] for c in self.features_],
            }
        )

    def selection_report(self) -> pd.DataFrame:
        return pd.DataFrame(self.selection_)
