"""Modelo portable para entornos sin el pickle: booster en texto + calibrador en JSON.

Kaggle puntúa el test oculto en su propia imagen, con otra versión de LightGBM y de
scikit-learn. Un ``joblib`` de ``LGBMClassifier`` + ``LogisticRegression`` puede no cargar o
cambiar en silencio. Por eso solo se guarda lo estable:

- ``booster.txt``: ``Booster.model_to_string()``, el formato de texto de LightGBM, compatible
  entre versiones;
- ``model.json``: variables en orden, parámetros de Platt (PD = σ(a + b · logit(p))), nombre
  del run, SHA-256 de la lista de variables y el perfil de nulos de entrada
  (``monitoring.input_checks``) para el control fail-loud.

``predict_pd`` reproduce la PD del bundle (lo comprueba un test).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config
from credit_risk.monitoring.input_checks import (
    RULES,
    NullCheckCfg,
    assert_null_rates,
    null_profile,
)


def null_check_cfg(cfg: Config) -> NullCheckCfg:
    m = cfg.monitoring
    return NullCheckCfg(
        m.input_null_tol_min,
        m.input_null_tol_mult,
        m.input_full_null_ref,
        m.input_full_null_p,
        m.input_min_rows,
    )


def run_leakage_mode(cfg: Config, run_name: str) -> str:
    """Modo de fechas (strict/competition) con el que se entrenó el run: decide cómo se
    construyen sus variables y viaja con el modelo (Kaggle, API)."""
    report = Path(cfg.paths.reports) / "metrics" / f"{run_name}.json"
    return json.loads(report.read_text(encoding="utf-8"))["leakage_mode"]


def run_input_check(cfg: Config, run_name: str, features: list[str]) -> tuple[str, dict]:
    """Modo de fechas y perfil de nulos de entrada del run (``monitoring.input_checks``).

    Referencia: el OOT (últimas ``split.holdout_weeks`` semanas); variación: las últimas
    ``monitoring.input_null_var_weeks``.
    """
    from credit_risk.models.train import load_feature_frame

    mode = run_leakage_mode(cfg, run_name)
    cfg = cfg.model_copy(update={"leakage": cfg.leakage.model_copy(update={"mode": mode})})
    check_cfg = null_check_cfg(cfg)
    df = load_feature_frame(cfg, features, "train")
    weeks = df[cfg.data.week_col]
    last = int(weeks.max())
    ref = (last - cfg.split.holdout_weeks + 1, last)
    var = (last - cfg.monitoring.input_null_var_weeks + 1, last)
    profile = null_profile(df, features, weeks, ref, var, check_cfg)
    return mode, {
        "cfg": asdict(check_cfg),
        "ref_weeks": list(ref),
        "var_weeks": list(var),
        "null_profile": profile,
    }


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
    features = list(bundle["features"])
    mode, input_check = run_input_check(cfg, run_name, features)
    (out / "booster.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
    meta = {
        "run_name": run_name,
        "leakage_mode": mode,
        "features": features,
        "calibration": {"method": cal.method, **cal.params()},
        "feature_list_sha256": bundle.get("feature_list_sha256"),
        "lightgbm_version": __import__("lightgbm").__version__,
        "input_check": input_check,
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

    def check_inputs(self, df: pd.DataFrame, rules: tuple[str, ...] = RULES) -> None:
        """Fail-loud: ``InputDriftError`` si los nulos por variable salen del perfil."""
        ic = self.meta["input_check"]
        assert_null_rates(df, ic["null_profile"], NullCheckCfg(**ic["cfg"]), rules)

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(df))

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(df)
        c = self.meta["calibration"]
        if c["method"] == "none":
            return raw
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(c["intercept"] + c["slope"] * np.log(p / (1 - p)))))
