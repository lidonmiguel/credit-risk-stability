"""Calibración de probabilidades y conversión PD → puntuación."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class Calibrator:
    """Ajusta un mapeo score bruto → PD calibrada sobre un conjunto *out-of-time*."""

    def __init__(self, method: str = "isotonic"):
        if method not in {"isotonic", "sigmoid", "none"}:
            raise ValueError(f"Método de calibración no soportado: {method}")
        self.method = method
        self._model = None

    def fit(self, raw: np.ndarray, y: np.ndarray) -> Calibrator:
        raw = np.asarray(raw, dtype=float)
        if self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(
                raw, y
            )
        elif self.method == "sigmoid":
            self._model = LogisticRegression().fit(_logit(raw).reshape(-1, 1), y)
        return self

    def params(self) -> dict[str, float]:
        """Parámetros del mapeo (Platt: PD = σ(intercepto + pendiente · logit(score)))."""
        if self.method == "sigmoid" and self._model is not None:
            return {
                "intercept": float(self._model.intercept_[0]),
                "slope": float(self._model.coef_[0][0]),
            }
        return {}

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if self.method == "none" or self._model is None:
            return raw
        if self.method == "isotonic":
            return self._model.predict(raw)
        return self._model.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


def rolling_recalibration(
    raw: np.ndarray,
    y: np.ndarray,
    weeks: np.ndarray,
    target_weeks,
    window: int = 8,
    label_lag: int = 0,
    method: str = "sigmoid",
) -> tuple[np.ndarray, list[dict]]:
    """Challenger de recalibración: para cada semana ``w`` de ``target_weeks``, un calibrador
    ajustado con las ``window`` semanas etiquetadas más recientes, ``[w − lag − window,
    w − lag − 1]``.

    - **Sin fuga:** nunca usa la etiqueta de la propia semana ni de las ``label_lag``
      anteriores.
    - ``label_lag`` modela el retraso con que se conoce el impago; con 0 es la cota optimista.
    - El modelo (y el orden de los scores) no cambia: solo el mapeo score → PD.

    Devuelve las PD de las filas de ``target_weeks`` (NaN en el resto) y los parámetros de
    cada ajuste.
    """
    raw, y, weeks = np.asarray(raw, float), np.asarray(y), np.asarray(weeks)
    out = np.full(len(raw), np.nan)
    fits = []
    for w in target_weeks:
        lo, hi = w - label_lag - window, w - label_lag - 1
        train = (weeks >= lo) & (weeks <= hi)
        if train.sum() == 0 or y[train].sum() == 0:
            raise ValueError(f"Semana {w}: sin datos etiquetados en {lo}–{hi}")
        cal = Calibrator(method).fit(raw[train], y[train])
        cur = weeks == w
        out[cur] = cal.transform(raw[cur])
        fits.append({"week": int(w), "fit_weeks": f"{lo}-{hi}", **cal.params()})
    return out, fits


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pd_to_score(
    pd_: np.ndarray, base_score: float = 600, base_odds: float = 50, pdo: float = 20
) -> np.ndarray:
    """Convención de scorecards: score = offset + factor · ln(odds_buenos/malos).

    Con base_score=600, base_odds=50 y pdo=20: un cliente con odds 50:1 obtiene 600 puntos
    y cada 20 puntos más se duplican las odds.
    """
    pd_ = np.clip(np.asarray(pd_, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return offset + factor * np.log((1 - pd_) / pd_)
