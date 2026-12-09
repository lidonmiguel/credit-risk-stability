"""Orquestación del entrenamiento con validación temporal y tracking en MLflow."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from credit_risk.config import Config, load_yaml
from credit_risk.data.split import holdout_split, temporal_folds
from credit_risk.evaluation.metrics import (
    expected_calibration_error,
    gini_stability,
    ks_statistic,
    weekly_gini,
)
from credit_risk.features.build import (
    feature_list_path,
    file_sha256,
    load_feature_list,
    resolve_model_features,
    select_model_features,
)
from credit_risk.models.calibration import Calibrator


def features_path(cfg: Config, split: str) -> Path:
    """Un dataset por modo anti-fuga (strict y competition nunca se mezclan).

    Es un directorio de partes ``part-*.parquet`` (una por lote de case_id): se lee con
    ``pd.read_parquet(path, columns=...)`` o ``pl.scan_parquet(path / "*.parquet")``.
    """
    return Path(cfg.paths.processed) / f"{split}_features_{cfg.leakage.mode}"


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

        t = cfg.tracking
        mlflow.set_tracking_uri(t.mlflow_uri)
        if mlflow.get_experiment_by_name(t.experiment) is None:
            location = Path(t.artifact_location).resolve().as_uri()
            mlflow.create_experiment(t.experiment, artifact_location=location)
        mlflow.set_experiment(t.experiment)
        return mlflow, mlflow.start_run(run_name=run_name)
    except ImportError:
        return None, nullcontext()


def load_training_frame(cfg: Config, features: list[str]) -> pd.DataFrame:
    """Claves, target y ``features`` del dataset de train: solo esas columnas (tiene ~1.200)."""
    path = features_path(cfg, "train")
    if not path.is_dir():
        raise FileNotFoundError(f"Falta {path}: genera las features con `credit-risk features`")
    d = cfg.data
    available = set(pq.read_schema(next(path.glob("*.parquet"))).names)
    cols = [
        c for c in dict.fromkeys([d.id_col, d.week_col, d.target_col, *features]) if c in available
    ]
    return pd.read_parquet(path, columns=cols)


def score_metrics(
    y: np.ndarray | pd.Series, score: np.ndarray, weeks: np.ndarray | pd.Series, prefix: str
) -> dict[str, float]:
    """Métrica oficial con sus componentes, AUC y KS de un conjunto de predicciones."""
    res = pd.DataFrame({"w": np.asarray(weeks), "y": np.asarray(y), "s": np.asarray(score)})
    comp = gini_stability(res, "w", "y", "s", return_components=True)
    out = {f"{prefix}_{k}": float(v) for k, v in comp.items()}
    out[f"{prefix}_auc"] = float(roc_auc_score(res["y"], res["s"]))
    out[f"{prefix}_ks"] = ks_statistic(res["y"], res["s"])
    return out


def calibration_metrics(
    y: np.ndarray | pd.Series, pd_: np.ndarray, prefix: str
) -> dict[str, float]:
    """ECE (bins por cuantiles) y O/E (impagos observados / esperados) de una PD."""
    y = np.asarray(y)
    return {
        f"{prefix}_ece": expected_calibration_error(y, pd_),
        f"{prefix}_oe": float(y.sum() / max(np.sum(pd_), 1e-12)),
    }


def _fit(mcfg: dict, Xtr, ytr, Xva, yva):
    if mcfg["type"] == "gbdt":
        from credit_risk.models.gbdt import fit_lgbm

        return fit_lgbm(
            Xtr,
            ytr,
            Xva,
            yva,
            mcfg["params"],
            mcfg.get("monotone_constraints"),
            mcfg.get("early_stopping_rounds", 200),
        )
    from credit_risk.models.scorecard import Scorecard

    return Scorecard(
        max_bins=mcfg["woe"]["max_bins"],
        min_bin_share=mcfg["woe"]["min_bin_share"],
        min_iv=mcfg.get("min_iv", 0.02),
        C=mcfg["logistic"]["C"],
        max_features=mcfg["max_features"],
    ).fit(Xtr, ytr)


def _predict(mcfg: dict, model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if mcfg["type"] == "gbdt" else model.predict_proba(X)


def train(cfg: Config, model_cfg_path: str | Path) -> dict[str, float]:
    """Entrena con folds temporales desde ``train_from_week``, recalibra en las semanas de
    calibración del desarrollo (D4) y evalúa en el OOT. Registra todo en MLflow.

    - **Validación:** folds *expanding window* con embargo sobre las semanas
      [``train_from_week``, último desarrollo]; OOF = predicción de cada fold en su bloque.
    - **OOT:** media de las PD de los modelos de los folds. Métrica oficial sobre el score
      bruto (solo depende del orden; una recalibración monótona no la cambia).
    - **Calibración:** se ajusta sobre el OOF de ``split.calibration_weeks`` y se evalúa en
      el OOT (ECE y O/E, antes y después).
    """
    mcfg = load_yaml(model_cfg_path)
    d = cfg.data
    flist_path = feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, mcfg["type"])
    if not flist_path.is_file():
        raise FileNotFoundError(
            f"Falta {flist_path}: genera la lista con `credit-risk select-features` (ADR-006)"
        )
    flist = load_feature_list(flist_path)
    df = load_training_frame(cfg, flist["features"])
    candidates = select_model_features(df, d, cfg.leakage)  # R0: falla si hay tiempo absoluto
    feats = resolve_model_features(candidates, flist)
    print(f"{len(feats)} features de {flist_path}")

    dev_idx, oot_idx = holdout_split(df[d.week_col], cfg.split.holdout_weeks)
    dev, oot = df.iloc[dev_idx], df.iloc[oot_idx]
    # R4 (ADR-006): con fuentes que aparecen a mitad del periodo, se entrena desde su aparición
    start = int(flist.get("train_from_week", 0))
    dev = dev[dev[d.week_col] >= start]
    print(
        f"desarrollo: semanas {start}–{dev[d.week_col].max()}, {len(dev):,} casos; OOT {len(oot):,}"
    )

    oof = pd.Series(np.nan, index=dev.index)
    models, folds = [], []
    split = cfg.split
    for k, (tr, va) in enumerate(
        temporal_folds(dev[d.week_col], split.n_folds, split.valid_weeks, split.gap_weeks)
    ):
        Xtr, ytr = dev.iloc[tr][feats], dev.iloc[tr][d.target_col]
        Xva, yva = dev.iloc[va][feats], dev.iloc[va][d.target_col]
        m = _fit(mcfg, Xtr, ytr, Xva, yva)
        oof.iloc[va] = _predict(mcfg, m, Xva)
        wtr, wva = dev.iloc[tr][d.week_col], dev.iloc[va][d.week_col]
        fold = {
            "fold": k,
            "train_weeks": f"{wtr.min()}-{wtr.max()}",
            "valid_weeks": f"{wva.min()}-{wva.max()}",
            "n_train": len(tr),
            "n_valid": len(va),
            "valid_auc": float(roc_auc_score(yva, oof.iloc[va])),
        }
        if mcfg["type"] == "scorecard":
            fold["n_model_features"] = len(m.features_)
        folds.append(fold)
        models.append(m)
        print(
            f"fold {k}: train {fold['train_weeks']} valid {fold['valid_weeks']} "
            f"AUC {fold['valid_auc']:.4f}"
        )

    has_oof = oof.notna()
    metrics = score_metrics(
        dev.loc[has_oof, d.target_col], oof[has_oof], dev.loc[has_oof, d.week_col], "oof"
    )
    raw_oot = np.mean([_predict(mcfg, m, oot[feats]) for m in models], axis=0)
    metrics |= score_metrics(oot[d.target_col], raw_oot, oot[d.week_col], "oot")

    # Recalibración (D4): OOF de las semanas de calibración del desarrollo, nunca el OOT
    method = mcfg.get("calibration", {}).get("method", "none")
    mask = has_oof & calibration_mask(dev[d.week_col], cfg)
    cal = Calibrator(method).fit(oof[mask].to_numpy(), dev.loc[mask, d.target_col].to_numpy())
    pd_oot = cal.transform(raw_oot)
    metrics |= calibration_metrics(oot[d.target_col], raw_oot, "oot_raw")
    metrics |= calibration_metrics(oot[d.target_col], pd_oot, "oot")
    metrics |= calibration_metrics(
        dev.loc[mask, d.target_col], cal.transform(oof[mask].to_numpy()), "calwin"
    )
    metrics |= {
        "n_features": float(len(feats)),
        "train_from_week": float(start),
        "n_dev": float(len(dev)),
        "n_oot": float(len(oot)),
        "n_calibration": float(mask.sum()),
    }
    weekly = weekly_gini(
        oot[[d.week_col, d.target_col]].assign(score=raw_oot), d.week_col, d.target_col
    )

    run_name = f"{mcfg['name']}_{cfg.leakage.mode}"
    report = {
        "run_name": run_name,
        "model": mcfg["name"],
        "leakage_mode": cfg.leakage.mode,
        "calibration": {"method": method, "weeks": list(split.calibration_weeks or [])},
        "metrics": metrics,
        "folds": folds,
        "weekly_gini_oot": {int(k): float(v) for k, v in weekly.items()},
        "feature_list": {"path": flist_path.as_posix(), "sha256": file_sha256(flist_path)},
    }
    if mcfg["type"] == "scorecard":
        report["coefficients_last_fold"] = (
            models[-1]
            .coefficients()
            .sort_values("coef", key=abs, ascending=False)
            .to_dict(orient="records")
        )
    out = Path(cfg.paths.reports) / "metrics" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")

    mlflow, run = _mlflow_run(cfg, run_name)
    with run:
        if mlflow:
            mlflow.log_params(
                {
                    "model": mcfg["name"],
                    "model_type": mcfg["type"],
                    "leakage_mode": cfg.leakage.mode,
                    "n_features": len(feats),
                    "train_from_week": start,
                    "n_folds": split.n_folds,
                    "valid_weeks": split.valid_weeks,
                    "gap_weeks": split.gap_weeks,
                    "holdout_weeks": split.holdout_weeks,
                    "calibration_method": method,
                    "calibration_weeks": str(split.calibration_weeks),
                    "feature_list_sha256": report["feature_list"]["sha256"],
                }
            )
            mlflow.log_metrics(metrics)
            for w, g in weekly.items():
                mlflow.log_metric("oot_weekly_gini", float(g), step=int(w))
            mlflow.log_artifact(str(flist_path))
            mlflow.log_artifact(str(model_cfg_path))
            mlflow.log_artifact(str(out))
            mlflow.set_tags({"stage": "baseline" if mcfg["type"] == "scorecard" else "candidate"})
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=1))
    return metrics
