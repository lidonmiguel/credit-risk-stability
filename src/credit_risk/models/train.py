"""Orquestación del entrenamiento con validación temporal y tracking en MLflow."""

from __future__ import annotations

import json
from contextlib import nullcontext
from fnmatch import fnmatch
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
    return load_feature_frame(cfg, features, "train")


def load_feature_frame(cfg: Config, features: list[str], split: str) -> pd.DataFrame:
    """Claves, target (si existe) y ``features`` del dataset de features de ``split``."""
    path = features_path(cfg, split)
    if not path.is_dir():
        raise FileNotFoundError(f"Falta {path}: genera las features con `credit-risk features`")
    d = cfg.data
    available = set(pq.read_schema(next(path.glob("*.parquet"))).names)
    cols = [
        c for c in dict.fromkeys([d.id_col, d.week_col, d.target_col, *features]) if c in available
    ]
    df = pd.read_parquet(path, columns=cols)
    # Booleanas con nulos: pandas las lee como object (True/False/None). Se pasan a float
    # (1/0/NaN) para que LightGBM las acepte y trate el nulo como ausente, igual que la WoE.
    for c in df.select_dtypes(include="object").columns:
        if c in features and df[c].dropna().map(type).eq(bool).all():
            df[c] = df[c].astype("float32")
    return df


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


def final_train_weeks(cfg: Config, start: int, last_dev: int) -> tuple[int, int]:
    """Semanas del modelo final (ADR-007): de ``start`` hasta antes de la ventana de
    calibración menos el embargo. El calibrador se ajusta con los scores de ESTE modelo en
    semanas que no ha visto (10–66 → embargo 67–68 → calibración 69–76)."""
    if cfg.split.calibration_weeks is None:
        return start, last_dev
    end = cfg.split.calibration_weeks[0] - cfg.split.gap_weeks - 1
    if end <= start:
        raise ValueError(f"sin semanas para el modelo final: {start}–{end}")
    return start, end


def _scorecard(mcfg: dict):
    from credit_risk.models.scorecard import Scorecard

    sel = mcfg.get("selection", {})
    return Scorecard(
        max_bins=mcfg["woe"]["max_bins"],
        min_bin_share=mcfg["woe"]["min_bin_share"],
        monotonic=bool(mcfg["woe"].get("monotonic", False)),
        min_iv=mcfg.get("min_iv", 0.02),
        C=mcfg["logistic"]["C"],
        max_features=mcfg["max_features"],
        max_corr=sel.get("max_corr"),
        max_vif=sel.get("max_vif"),
        enforce_sign=bool(sel.get("enforce_sign", False)),
    )


def _fit(mcfg: dict, Xtr, ytr, Xva=None, yva=None, n_estimators: int | None = None):
    """Ajusta un modelo. GBDT: con early stopping sobre (Xva, yva) en los folds; en el modelo
    final, sin validación y con ``n_estimators`` fijo (media de las mejores iteraciones)."""
    if mcfg["type"] == "gbdt":
        from credit_risk.models.gbdt import fit_lgbm, fit_lgbm_fixed

        if n_estimators is not None:
            return fit_lgbm_fixed(
                Xtr, ytr, mcfg["params"], mcfg.get("monotone_constraints"), n_estimators
            )
        return fit_lgbm(
            Xtr,
            ytr,
            Xva,
            yva,
            mcfg["params"],
            mcfg.get("monotone_constraints"),
            mcfg.get("early_stopping_rounds", 200),
        )
    return _scorecard(mcfg).fit(Xtr, ytr)


def _predict(mcfg: dict, model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if mcfg["type"] == "gbdt" else model.predict_proba(X)


def run_folds(cfg: Config, mcfg: dict, dev: pd.DataFrame, feats: list[str], on_fold=None):
    """Folds temporales *expanding window* con embargo sobre ``dev``.

    Devuelve las predicciones OOF, el resumen de cada fold y las mejores iteraciones (GBDT).
    ``on_fold(k, fold)`` se llama tras cada fold (el tuning lo usa para podar con Optuna).
    """
    d, split = cfg.data, cfg.split
    oof = pd.Series(np.nan, index=dev.index)
    folds, best_iters = [], []
    for k, (tr, va) in enumerate(
        temporal_folds(dev[d.week_col], split.n_folds, split.valid_weeks, split.gap_weeks)
    ):
        Xtr, ytr = dev.iloc[tr][feats], dev.iloc[tr][d.target_col]
        Xva, yva = dev.iloc[va][feats], dev.iloc[va][d.target_col]
        m = _fit(mcfg, Xtr, ytr, Xva, yva)
        del Xtr
        oof.iloc[va] = _predict(mcfg, m, Xva)
        wtr, wva = dev.iloc[tr][d.week_col], dev.iloc[va][d.week_col]
        va_res = dev.iloc[va][[d.week_col, d.target_col]].assign(s=oof.iloc[va])
        fold = {
            "fold": k,
            "train_weeks": f"{wtr.min()}-{wtr.max()}",
            "valid_weeks": f"{wva.min()}-{wva.max()}",
            "n_train": len(tr),
            "n_valid": len(va),
            "valid_auc": float(roc_auc_score(yva, oof.iloc[va])),
            "valid_mean_gini": float(weekly_gini(va_res, d.week_col, d.target_col, "s").mean()),
        }
        if mcfg["type"] == "scorecard":
            fold["n_model_features"] = len(m.features_)
        else:
            fold["best_iteration"] = int(m.best_iteration_ or m.n_estimators)
            best_iters.append(fold["best_iteration"])
        folds.append(fold)
        print(
            f"fold {k}: train {fold['train_weeks']} valid {fold['valid_weeks']} "
            f"AUC {fold['valid_auc']:.4f}"
        )
        if on_fold is not None:
            on_fold(k, fold)
    return oof, folds, best_iters


LAG_SUSPECTS = "@lag_suspects"


def lag_suspects(flist: dict) -> list[str]:
    """Variables conservadas con la nota "ablación de fuga" en el artefacto (ADR-006)."""
    return [
        d["feature"]
        for d in flist.get("decisions", [])
        if d["action"] == "keep" and "ablación de fuga" in d["reason"]
    ]


def prepare(
    cfg: Config,
    mcfg: dict,
    exclude: tuple[str, ...] = (),
    train_from_week: int | None = None,
    feature_list: str | Path | None = None,
):
    """Datos de un entrenamiento: lista de features (ADR-006), desarrollo y OOT.

    - ``exclude`` (y ``exclude`` de la config del modelo): patrones ``fnmatch`` de variables
      que se quitan (ablación y champion, ADR-005/008). ``@lag_suspects`` = las sospechosas
      de desfase del artefacto.
    - ``train_from_week``: fuerza la primera semana de desarrollo (por defecto, la del
      artefacto, R4).
    - ``feature_list``: otro artefacto (p. ej. el de ``strict`` con datos ``competition``, para
      comparar solo la política anti-fuga con las mismas variables).
    - ``monotone_constraints: auto`` en la config del modelo: vector del artefacto (semana 3).
    """
    d, split = cfg.data, cfg.split
    flist_path = Path(
        feature_list or feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, mcfg["type"])
    )
    if not flist_path.is_file():
        raise FileNotFoundError(
            f"Falta {flist_path}: genera la lista con `credit-risk select-features` (ADR-006)"
        )
    flist = load_feature_list(flist_path)
    patterns: list[str] = []
    for pat in (*mcfg.get("exclude", []), *exclude):
        patterns += lag_suspects(flist) if pat == LAG_SUSPECTS else [pat]
    exclude = tuple(patterns)
    if mcfg.get("monotone_constraints") in ("none", None):
        mcfg["monotone_constraints"] = {}
    elif mcfg.get("monotone_constraints") == "auto":
        vec = flist.get("monotone_constraints") or [0] * len(flist["features"])
        mcfg["monotone_constraints"] = {
            f: c for f, c in zip(flist["features"], vec, strict=True) if c
        }
    df = load_training_frame(cfg, flist["features"])
    # R0: falla si hay tiempo absoluto o atributos protegidos
    candidates = select_model_features(
        df, d, cfg.leakage, cfg.features.selection.protected_attributes
    )
    feats = resolve_model_features(candidates, flist)
    # Cada patrón tiene que quitar algo: uno sin coincidencias (una errata, un salto de línea
    # \r colado desde un fichero) daría un run "sin X" idéntico al de referencia, en silencio
    unmatched = [pat for pat in exclude if not any(fnmatch(f, pat) for f in feats)]
    if unmatched:
        raise ValueError(f"Patrones de exclusión sin coincidencias: {unmatched!r}")
    dropped = [f for f in feats if any(fnmatch(f, pat) for pat in exclude)]
    feats = [f for f in feats if f not in dropped]
    if mcfg.get("monotone_constraints"):  # solo las de las variables que entran al modelo
        mcfg["monotone_constraints"] = {
            f: c for f, c in mcfg["monotone_constraints"].items() if f in feats
        }
    df = df.drop(columns=dropped)
    print(f"{len(feats)} features de {flist_path} ({len(dropped)} excluidas)")

    dev_idx, oot_idx = holdout_split(df[d.week_col], split.holdout_weeks)
    dev, oot = df.iloc[dev_idx], df.iloc[oot_idx]
    # R4 (ADR-006): con fuentes que aparecen a mitad del periodo, se entrena desde su aparición
    start = int(flist.get("train_from_week", 0) if train_from_week is None else train_from_week)
    dev = dev[dev[d.week_col] >= start]
    print(f"desarrollo: semanas {start}–{int(dev[d.week_col].max())}, {len(dev):,} casos")
    return flist_path, feats, dropped, dev, oot, start


def save_run(
    cfg: Config,
    run_name: str,
    bundle: dict,
    preds: pd.DataFrame,
) -> Path:
    """Modelo final + calibrador (``model.joblib``) y predicciones por caso de la ventana de
    calibración y del OOT (``predictions.parquet``) en ``paths.models/<run>/``.

    Las predicciones permiten el análisis posterior (SHAP, equidad, estrategia de cortes,
    swap-set) sin reentrenar.
    """
    import joblib

    out = Path(cfg.paths.models) / run_name
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "model.joblib")
    preds.to_parquet(out / "predictions.parquet", index=False)
    return out


def load_run(cfg: Config, run_name: str) -> tuple[dict, pd.DataFrame]:
    import joblib

    out = Path(cfg.paths.models) / run_name
    return joblib.load(out / "model.joblib"), pd.read_parquet(out / "predictions.parquet")


def train(
    cfg: Config,
    model_cfg_path: str | Path,
    exclude: tuple[str, ...] = (),
    train_from_week: int | None = None,
    run_name: str | None = None,
    feature_list: str | Path | None = None,
) -> dict[str, float]:
    """Folds para varianza e hiperparámetros; modelo final + calibrador para el OOT (ADR-007).

    - **Folds:** *expanding window* con embargo sobre [``train_from_week``, último
      desarrollo]. Dan las métricas OOF y su dispersión entre folds; no puntúan el OOT.
    - **Modelo final:** entrenado en ``final_train_weeks`` (10–66).
    - **Calibrador (D4):** ajustado con los scores del modelo final en
      ``split.calibration_weeks`` (69–76), que el modelo no ha visto.
    - **OOT:** puntuado con el modelo final (métrica oficial, sobre el score bruto: solo
      depende del orden) y con el calibrador (ECE y O/E, antes y después).

    El reentreno con más semanas es solo para el envío a Kaggle y va aparte.
    """
    mcfg = load_yaml(model_cfg_path)
    d, split = cfg.data, cfg.split
    flist_path, feats, dropped, dev, oot, start = prepare(
        cfg, mcfg, exclude, train_from_week, feature_list
    )
    last_dev = int(dev[d.week_col].max())

    # ---------------------------------------------------------------- folds (varianza)
    oof, folds, best_iters = run_folds(cfg, mcfg, dev, feats)
    has_oof = oof.notna()
    metrics = score_metrics(
        dev.loc[has_oof, d.target_col], oof[has_oof], dev.loc[has_oof, d.week_col], "oof"
    )
    fold_auc = np.array([f["valid_auc"] for f in folds])
    metrics |= {"fold_auc_mean": float(fold_auc.mean()), "fold_auc_sd": float(fold_auc.std())}

    # ---------------------------------------------------------------- modelo final
    lo, hi = final_train_weeks(cfg, start, last_dev)
    in_final = dev[d.week_col].between(lo, hi)
    n_est = int(np.mean(best_iters)) if best_iters else None
    final = _fit(
        mcfg, dev.loc[in_final, feats], dev.loc[in_final, d.target_col], n_estimators=n_est
    )
    print(f"modelo final: semanas {lo}–{hi}, {int(in_final.sum()):,} casos")

    # Calibrador (D4) con los scores del modelo final en la ventana de calibración
    method = mcfg.get("calibration", {}).get("method", "none")
    in_cal = calibration_mask(dev[d.week_col], cfg)
    if split.calibration_weeks is None:
        in_cal &= False
    raw_cal = _predict(mcfg, final, dev.loc[in_cal, feats]) if in_cal.any() else np.array([])
    cal = Calibrator(method if in_cal.any() else "none").fit(
        raw_cal, dev.loc[in_cal, d.target_col].to_numpy()
    )

    raw_oot = _predict(mcfg, final, oot[feats])
    pd_oot = cal.transform(raw_oot)
    metrics |= score_metrics(oot[d.target_col], raw_oot, oot[d.week_col], "oot")
    metrics |= calibration_metrics(oot[d.target_col], raw_oot, "oot_raw")
    metrics |= calibration_metrics(oot[d.target_col], pd_oot, "oot")
    if in_cal.any():
        metrics |= calibration_metrics(dev.loc[in_cal, d.target_col], raw_cal, "calwin_raw")
        metrics |= calibration_metrics(
            dev.loc[in_cal, d.target_col], cal.transform(raw_cal), "calwin"
        )
    metrics |= {
        "n_features": float(len(feats)),
        "train_from_week": float(start),
        "n_dev": float(len(dev)),
        "n_final": float(in_final.sum()),
        "n_oot": float(len(oot)),
        "n_calibration": float(in_cal.sum()),
    }
    if mcfg["type"] == "scorecard":
        metrics["n_model_features"] = float(len(final.features_))
    weekly = weekly_gini(
        oot[[d.week_col, d.target_col]].assign(score=raw_oot), d.week_col, d.target_col
    )

    run_name = run_name or f"{mcfg['name']}_{cfg.leakage.mode}"
    report = {
        "run_name": run_name,
        "model": mcfg["name"],
        "leakage_mode": cfg.leakage.mode,
        "final_model": {"train_weeks": f"{lo}-{hi}", "n_estimators": n_est},
        "excluded": {"patterns": [*mcfg.get("exclude", []), *exclude], "features": dropped},
        "monotone_constraints": mcfg.get("monotone_constraints") or {},
        "calibration": {
            "method": cal.method,
            "weeks": list(split.calibration_weeks or []),
            "params": cal.params(),
        },
        "metrics": metrics,
        "folds": folds,
        "weekly_gini_oot": {int(k): float(v) for k, v in weekly.items()},
        "feature_list": {"path": flist_path.as_posix(), "sha256": file_sha256(flist_path)},
    }
    if mcfg["type"] == "scorecard":
        report["coefficients"] = (
            final.coefficients()
            .sort_values("coef", key=abs, ascending=False)
            .to_dict(orient="records")
        )
        report["selection"] = final.selection_report().to_dict(orient="records")
    out = Path(cfg.paths.reports) / "metrics" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + chr(10), encoding="utf-8"
    )

    pred_cols = [d.id_col, d.week_col, d.target_col]
    preds = pd.concat(
        [
            dev.loc[in_cal, pred_cols].assign(
                sample="calibration", score=raw_cal, pd=cal.transform(raw_cal)
            ),
            oot[pred_cols].assign(sample="oot", score=raw_oot, pd=pd_oot),
        ],
        ignore_index=True,
    )
    bundle = {
        "model": final,
        "calibrator": cal,
        "features": feats,
        "model_cfg": mcfg,
        "run_name": run_name,
        "final_train_weeks": [lo, hi],
        "feature_list_sha256": report["feature_list"]["sha256"],
    }
    run_dir = save_run(cfg, run_name, bundle, preds)
    print(f"modelo y predicciones -> {run_dir}")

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
                    "final_train_weeks": f"{lo}-{hi}",
                    "n_folds": split.n_folds,
                    "valid_weeks": split.valid_weeks,
                    "gap_weeks": split.gap_weeks,
                    "holdout_weeks": split.holdout_weeks,
                    "calibration_method": cal.method,
                    "calibration_weeks": str(split.calibration_weeks),
                    "feature_list_sha256": report["feature_list"]["sha256"],
                    "excluded": ",".join(exclude) or "-",
                    "n_monotone": len(mcfg.get("monotone_constraints") or {}),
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
