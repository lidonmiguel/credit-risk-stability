"""Modelo portable para entornos sin el pickle: booster en texto + calibrador en JSON.

Kaggle puntúa el test oculto en su propia imagen, con otra versión de LightGBM y de
scikit-learn. Un ``joblib`` de ``LGBMClassifier`` + ``LogisticRegression`` puede no cargar o
cambiar en silencio. Por eso solo se guarda lo estable:

- ``booster.txt``: ``Booster.model_to_string()``, el formato de texto de LightGBM, compatible
  entre versiones;
- ``model.json``: variables en orden, parámetros de Platt (PD = σ(a + b · logit(p))), nombre
  del run y SHA-256 de la lista de variables.

``predict_pd`` reproduce la PD del bundle (lo comprueba un test).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config


def export_portable(cfg: Config, run_name: str, out_dir: str | Path) -> Path:
    """Escribe ``booster.txt`` y ``model.json`` del run ``run_name`` en ``out_dir``."""
    from credit_risk.models.train import load_run

    bundle, _ = load_run(cfg, run_name)
    model, cal = bundle["model"], bundle["calibrator"]
    if not hasattr(model, "booster_"):
        raise TypeError("Solo GBDT: la scorecard no se exporta en formato portable")
    if cal.method not in {"sigmoid", "none"}:
        raise TypeError(f"Calibración {cal.method} no portable (solo Platt)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "booster.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
    meta = {
        "run_name": run_name,
        "features": list(bundle["features"]),
        "calibration": {"method": cal.method, **cal.params()},
        "feature_list_sha256": bundle.get("feature_list_sha256"),
        "lightgbm_version": __import__("lightgbm").__version__,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


class PortableModel:
    def __init__(self, booster, meta: dict):
        self.booster, self.meta = booster, meta
        self.features: list[str] = meta["features"]

    @classmethod
    def load(cls, model_dir: str | Path) -> PortableModel:
        import lightgbm as lgb

        d = Path(model_dir)
        booster = lgb.Booster(model_str=(d / "booster.txt").read_text(encoding="utf-8"))
        return cls(booster, json.loads((d / "model.json").read_text(encoding="utf-8")))

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Variables en el orden del modelo; las que falten, NaN; texto/booleano → float."""
        x = df.reindex(columns=self.features)
        for c in x.columns:
            if not pd.api.types.is_numeric_dtype(x[c]):
                x[c] = pd.to_numeric(x[c].map(lambda v: float(v) if isinstance(v, bool) else v),
                                     errors="coerce")  # fmt: skip
        return x.astype("float64")

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(df))

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(df)
        c = self.meta["calibration"]
        if c["method"] == "none":
            return raw
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(c["intercept"] + c["slope"] * np.log(p / (1 - p)))))
