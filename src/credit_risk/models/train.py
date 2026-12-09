"""Orquestación del entrenamiento con validación temporal y tracking en MLflow."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config, load_yaml
from credit_risk.data.split import holdout_split, temporal_folds
from credit_risk.evaluation.metrics import expected_calibration_error, gini_stability, ks_statistic
from credit_risk.features.build import (
    feature_list_path,
    load_feature_list,
    resolve_model_features,
    select_model_features,
)
from credit_risk.models.calibration import Calibrator


def features_path(cfg: Config, split: str) -> Path:
    """Un fichero por modo anti-fuga: strict y competition nunca se mezclan."""
    return Path(cfg.paths.processed) / f"{split}_features_{cfg.leakage.mode}.parquet"


def calibration_mask(weeks: pd.Series, cfg: Config) -> pd.Series:
    """Filas de desarrollo donde se ajusta la calibración (D4): ``split.calibration_weeks``.

    Sin ventana configurada, todo el desarrollo. Nunca incluye semanas del OOT: falla si la
    ventana se solapa con él.
    """
    if cfg.split.calibration_weeks is None:
        return pd.Series(True, index=weeks.index)
    lo, hi = cfg.split.calibration_weeks
    first_oot = int(weeks.max()) + 1 if len(weeks) else 0
    if hi >= first_oot:
        raise ValueError(f"calibration_weeks {lo}-{hi} invade el OOT (desde la semana {first_oot})")
    return weeks.between(lo, hi)


def _mlflow_run(cfg: Config, run_name: str):
    try:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking.mlflow_uri)
        mlflow.set_experiment(cfg.tracking.experiment)
        return mlflow, mlflow.start_run(run_name=run_name)
    except ImportError:
        return None, nullcontext()


def train(cfg: Config, model_cfg_path: str | Path) -> dict[str, float]:
    mcfg = load_yaml(model_cfg_path)
    df = pd.read_parquet(features_path(cfg, "train"))
    d = cfg.data
    candidates = select_model_features(df, d, cfg.leakage)  # R0: falla si hay tiempo absoluto
    flist_path = feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, mcfg["type"])
    if not flist_path.is_file():
        raise FileNotFoundError(
            f"Falta {flist_path}: genera la lista con `credit-risk select-features` (ADR-006)"
        )
    flist = load_feature_list(flist_path)
    feats = resolve_model_features(candidates, flist)
    print(f"{len(feats)} features de {flist_path} ({len(candidates)} columnas candidatas)")

    dev_idx, oot_idx = holdout_split(df[d.week_col], cfg.split.holdout_weeks)
    dev, oot = df.iloc[dev_idx], df.iloc[oot_idx]
    # R4 (ADR-006): con fuentes que aparecen a mitad del periodo, se entrena desde su aparición
    start = int(flist.get("train_from_week", 0))
    dev = dev[dev[d.week_col] >= start]
    print(f"desarrollo desde la semana {start}: {len(dev)} casos")

    mlflow, run = _mlflow_run(cfg, mcfg["name"])
    with run:
        oof = pd.Series(np.nan, index=dev.index)
        models = []
        for k, (tr, va) in enumerate(
            temporal_folds(
                dev[d.week_col], cfg.split.n_folds, cfg.split.valid_weeks, cfg.split.gap_weeks
            )
        ):
            Xtr, ytr = dev.iloc[tr][feats], dev.iloc[tr][d.target_col]
            Xva, yva = dev.iloc[va][feats], dev.iloc[va][d.target_col]
            if mcfg["type"] == "gbdt":
                from credit_risk.models.gbdt import fit_lgbm

                m = fit_lgbm(
                    Xtr,
                    ytr,
                    Xva,
                    yva,
                    mcfg["params"],
                    mcfg.get("monotone_constraints"),
                    mcfg.get("early_stopping_rounds", 200),
                )
                oof.iloc[va] = m.predict_proba(Xva)[:, 1]
            else:
                from credit_risk.models.scorecard import Scorecard

                sc = mcfg["woe"] | {
                    "C": mcfg["logistic"]["C"],
                    "max_features": mcfg["max_features"],
                }
                m = Scorecard(
                    max_bins=sc["max_bins"],
                    min_bin_share=sc["min_bin_share"],
                    C=sc["C"],
                    max_features=sc["max_features"],
                ).fit(Xtr, ytr)
                oof.iloc[va] = m.predict_proba(Xva)
            models.append(m)
            print(f"fold {k}: n_train={len(tr)} n_valid={len(va)}")

        # Predicción OOT = media de los modelos de cada fold
        def _predict(m, X):
            return m.predict_proba(X)[:, 1] if mcfg["type"] == "gbdt" else m.predict_proba(X)

        raw_oot = np.mean([_predict(m, oot[feats]) for m in models], axis=0)

        # Calibración sobre OOF de las semanas de calibración del desarrollo (nunca OOT)
        mask = oof.notna() & calibration_mask(dev[d.week_col], cfg)
        cal = Calibrator(mcfg.get("calibration", {}).get("method", "none")).fit(
            oof[mask].to_numpy(), dev.loc[mask, d.target_col].to_numpy()
        )
        pd_oot = cal.transform(raw_oot)

        res = oot[[d.week_col, d.target_col]].assign(score=pd_oot)
        metrics = gini_stability(res, d.week_col, d.target_col, "score", return_components=True)
        metrics |= {
            "ks_oot": ks_statistic(res[d.target_col], res["score"]),
            "ece_oot": expected_calibration_error(res[d.target_col], res["score"]),
        }
        if mlflow:
            mlflow.log_params({"model": mcfg["name"], "n_features": len(feats)})
            mlflow.log_metrics(metrics)
        print(metrics)
        return metrics
