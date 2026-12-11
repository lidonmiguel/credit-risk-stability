"""Ablación pre-registrada (ADR-005): coste de quitar cada bloque y decisión champion/challenger.

El protocolo (bloques, umbral y regla) vive en ``configs/ablation.yaml`` y se fijó antes de
ver resultados. Este módulo solo lo ejecuta: cada bloque se entrena con ``train`` (mismos
folds, semilla, modelo final 10–66 y calibrador 69–76) y se compara con la referencia.
"""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from credit_risk.config import Config, load_yaml
from credit_risk.features.build import feature_list_path, load_feature_list
from credit_risk.models.train import train

LAG_SUSPECTS = "@lag_suspects"
COMPARED = ("oot_stability", "oot_mean_gini", "oot_slope", "oot_resid_std", "oot_auc")


def lag_suspects(cfg: Config, model_type: str) -> list[str]:
    """Variables conservadas con la nota "ablación de fuga" en el artefacto (ADR-006)."""
    flist = load_feature_list(feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, model_type))
    return [
        d["feature"]
        for d in flist["decisions"]
        if d["action"] == "keep" and "ablación de fuga" in d["reason"]
    ]


def resolve_block(cfg: Config, model_type: str, patterns: list[str], features: list[str]):
    """Patrones del bloque → variables del modelo que coinciden (``@lag_suspects`` se expande)."""
    pats = []
    for p in patterns:
        pats += lag_suspects(cfg, model_type) if p == LAG_SUSPECTS else [p]
    return [f for f in features if any(fnmatch(f, p) for p in pats)]


def decide(cost: float, threshold: float) -> str:
    """Regla de ADR-005."""
    if cost < threshold:
        return "fuera del champion (coste < umbral)"
    return "champion sin el bloque; challenger con él (riesgo de modelo material)"


def ablate(
    cfg: Config, model_cfg_path: str | Path, protocol_path: str | Path, only: list[str] = ()
) -> dict[str, Any]:
    mcfg = load_yaml(model_cfg_path)
    proto = load_yaml(protocol_path)
    flist = load_feature_list(feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, "gbdt"))
    mode = cfg.leakage.mode
    print("== referencia (todas las variables del artefacto)")
    ref = train(cfg, model_cfg_path, run_name=f"ablation_reference_{mcfg['name']}_{mode}")
    rows = []
    for b in proto["blocks"]:
        if only and b["name"] not in only:
            continue
        feats = resolve_block(cfg, "gbdt", b["exclude"], flist["features"])
        row: dict[str, Any] = {"block": b["name"], "n_features": len(feats), "features": feats}
        tfw = b.get("train_from_week")
        if not feats and tfw is None:
            # el bloque ya no está en el modelo (lo quitaron R0–R7): coste 0 por construcción
            row |= {"cost": 0.0, "decision": "no está en el modelo (lo quitaron R0–R7)"}
            rows.append(row)
            continue
        print(f"== bloque {b['name']}: {len(feats)} variables, train_from_week={tfw}")
        m = train(
            cfg,
            model_cfg_path,
            exclude=tuple(feats),
            train_from_week=tfw,
            run_name=f"ablation_{b['name']}_{mcfg['name']}_{mode}",
        )
        cost = ref["oot_stability"] - m["oot_stability"]
        row |= {k: m[k] for k in COMPARED} | {
            "train_from_week": m["train_from_week"],
            "cost": cost,
            "decision": decide(cost, proto["threshold"]),
        }
        rows.append(row)
    return {
        "model": mcfg["name"],
        "threshold": proto["threshold"],
        "reference": {k: ref[k] for k in (*COMPARED, "train_from_week", "n_features")},
        "blocks": rows,
    }
