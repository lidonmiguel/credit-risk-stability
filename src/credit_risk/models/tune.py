"""Tuning de LightGBM con Optuna sobre los folds temporales (semana 3).

- **Objetivo:** la métrica de estabilidad (``gini_stability``) de las predicciones OOF de los
  folds temporales desde ``train_from_week`` (10): la misma que reporta ``train`` como
  ``oof_stability``. Nunca el OOT, que solo evalúa al final.
- **Presupuesto acotado:** ``n_trials`` ≤ 50, TPE con semilla y poda por mediana (tras cada
  fold se compara el Gini medio del fold con el de los trials anteriores en ese fold).
- **Coste:** los trials usan una submuestra sistemática de casos (``tuning.sample``) para que
  50 trials × 5 folds quepan en horas, no en días. El orden relativo de configuraciones se
  conserva bien con submuestras grandes; el modelo final se reentrena con todos los casos.
- **Trazabilidad:** un run padre en MLflow y un run anidado por trial (parámetros, métricas
  por fold, iteraciones, si se podó).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from credit_risk.config import Config, load_yaml
from credit_risk.models.train import _mlflow_run, prepare, run_folds, score_metrics

MAX_TRIALS = 50


def suggest(trial, space: dict[str, list]) -> dict[str, Any]:
    """Espacio de búsqueda desde la config: ``{param: [tipo, low, high]}``.

    Tipos: ``int``, ``logint`` (entero en escala log), ``float`` y ``log`` (float en escala log).
    """
    out = {}
    for name, (kind, lo, hi) in space.items():
        if kind in ("int", "logint"):
            out[name] = trial.suggest_int(name, int(lo), int(hi), log=kind == "logint")
        elif kind == "log":
            out[name] = trial.suggest_float(name, float(lo), float(hi), log=True)
        else:
            out[name] = trial.suggest_float(name, float(lo), float(hi))
    return out


def tune(cfg: Config, model_cfg_path: str | Path, n_trials: int | None = None) -> dict[str, Any]:
    import optuna

    mcfg = load_yaml(model_cfg_path)
    tcfg = mcfg["tuning"]
    n_trials = int(n_trials or tcfg.get("n_trials", MAX_TRIALS))
    if n_trials > MAX_TRIALS:
        raise ValueError(f"presupuesto acotado: como mucho {MAX_TRIALS} trials")
    d = cfg.data
    _, feats, _, dev, _, start = prepare(cfg, mcfg)
    step = max(1, len(dev) // int(tcfg.get("sample", len(dev))))
    dev = dev.iloc[::step]  # submuestra sistemática: todas las semanas, misma proporción
    print(f"tuning: {n_trials} trials sobre {len(dev):,} casos (1 de cada {step})")

    base = dict(mcfg["params"]) | dict(tcfg.get("fixed", {}))
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    mlflow, parent = _mlflow_run(cfg, f"tune_{mcfg['name']}_{cfg.leakage.mode}")
    history = []

    def objective(trial) -> float:
        params = base | suggest(trial, tcfg["space"])
        tmcfg = mcfg | {"params": params}

        def on_fold(k, fold):
            trial.report(fold["valid_mean_gini"], k)
            if trial.should_prune():
                raise optuna.TrialPruned()

        rec: dict[str, Any] = {"trial": trial.number, "params": params}
        try:
            oof, folds, iters = run_folds(cfg, tmcfg, dev, feats, on_fold)
        except optuna.TrialPruned:
            rec |= {"state": "pruned"}
            history.append(rec)
            _log_trial(mlflow, trial.number, params, rec)
            raise
        ok = oof.notna()
        m = score_metrics(dev.loc[ok, d.target_col], oof[ok], dev.loc[ok, d.week_col], "oof")
        rec |= {"state": "complete", "metrics": m, "folds": folds, "best_iters": iters}
        history.append(rec)
        _log_trial(mlflow, trial.number, params, rec)
        trial.set_user_attr("n_estimators", int(np.mean(iters)))
        return m["oof_stability"]

    with parent:
        study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
        best = study.best_trial
        result = {
            "model": mcfg["name"],
            "objective": "oof_stability",
            "n_trials": n_trials,
            "n_complete": sum(h["state"] == "complete" for h in history),
            "n_cases": len(dev),
            "train_from_week": start,
            "best_trial": best.number,
            "best_value": best.value,
            "best_params": base | best.params,
            "trials": history,
        }
        if mlflow:
            mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
            mlflow.log_metrics({"best_oof_stability": best.value})
    return result


def _log_trial(mlflow, number: int, params: dict, rec: dict) -> None:
    if not mlflow:
        return
    with mlflow.start_run(run_name=f"trial_{number:02d}", nested=True):
        mlflow.log_params(params)
        mlflow.set_tag("state", rec["state"])
        for f in rec.get("folds", []):
            mlflow.log_metric("fold_valid_mean_gini", f["valid_mean_gini"], step=f["fold"])
        if rec["state"] == "complete":
            mlflow.log_metrics(rec["metrics"])


def write_tuned_config(result: dict, model_cfg_path: str | Path, out_cfg: str | Path) -> Path:
    """Config del modelo con los mejores parámetros (sin la sección ``tuning``)."""
    mcfg = load_yaml(model_cfg_path)
    mcfg.pop("tuning", None)
    mcfg["name"] = f"{mcfg['name']}_tuned"
    mcfg["params"] = result["best_params"]
    out_cfg = Path(out_cfg)
    head = (
        f"# Generado por `credit-risk tune` desde {Path(model_cfg_path).as_posix()}: "
        f"trial {result['best_trial']}, oof_stability {result['best_value']:.4f}\n"
    )
    out_cfg.write_text(
        head + yaml.safe_dump(mcfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return out_cfg


def write_tuning_report(result: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
    )
    return path
