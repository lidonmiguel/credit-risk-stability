"""Pruebas cuantitativas del informe de validación (docs/validation_report.md).

    python scripts/validation_tests.py [--run lgbm_champion_strict]

Escribe en ``reports/validation/``:

- ``discrimination.csv``: Gini OOF frente a OOT (AUC y media semanal), pendiente, estabilidad;
- ``calibration_bands.csv``: O/E y test binomial por grado de la escala maestra de PD, en
  la ventana de calibración (69–76) y en el OOT (77–91);
- ``benchmark.csv``: champion frente a challengers y la scorecard (métricas ya registradas);
- ``summary.json``: Hosmer–Lemeshow y cifras clave.

Usa las predicciones guardadas de cada run (``models/<run>/predictions.parquet``): no
reentrena nada.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from credit_risk.config import load_config
from credit_risk.evaluation.metrics import band_calibration, gini, hosmer_lemeshow
from credit_risk.models.train import load_run

# Escala maestra de PD (grados). Los cortes de la estrategia (3,05 % y 5,59 %) caen dentro
# de G5 y G6; los grados no dependen del modelo, para comparar versiones.
MASTER_SCALE = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 1.0]
GRADES = [f"G{i}" for i in range(1, len(MASTER_SCALE))]
BENCHMARK = [
    "lgbm_champion_strict",
    "lgbm_tuned_strict",
    "lgbm_champion_no_age_strict",
    "lgbm_champion_minus_top5_strict",
    "lgbm_champion_competition",
    "scorecard_strict",
]
KEYS = ["oof_auc", "oof_stability", "oot_auc", "oot_mean_gini", "oot_slope", "oot_stability",
        "oot_ece", "oot_oe", "oot_ks"]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--run", default="lgbm_champion_strict")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg.paths.reports) / "validation"
    out.mkdir(parents=True, exist_ok=True)
    _, preds = load_run(cfg, a.run)
    report = json.loads((Path(cfg.paths.reports) / "metrics" / f"{a.run}.json").read_text("utf-8"))
    m = report["metrics"]

    # ---- discriminación: OOF frente a OOT
    oot = preds[preds["sample"] == "oot"]
    disc = pd.DataFrame(
        [
            {"sample": "OOF (folds)", "gini_auc": 2 * m["oof_auc"] - 1,
             "mean_weekly_gini": m["oof_mean_gini"], "slope": m["oof_slope"],
             "stability": m["oof_stability"]},
            {"sample": "OOT 77–91", "gini_auc": gini(oot["target"], oot["score"]),
             "mean_weekly_gini": m["oot_mean_gini"], "slope": m["oot_slope"],
             "stability": m["oot_stability"]},
        ]
    )  # fmt: skip
    disc.to_csv(out / "discrimination.csv", index=False)

    # ---- calibración por grado de la escala maestra
    rows, hl = [], {}
    for sample, name in [("calibration", "calibración 69–76"), ("oot", "OOT 77–91")]:
        s = preds[preds["sample"] == sample]
        grade = pd.cut(s["pd"], MASTER_SCALE, labels=GRADES, include_lowest=True)
        t = band_calibration(s["target"], s["pd"], grade).rename(columns={"band": "grade"})
        t.insert(0, "sample", name)
        rows.append(t)
        hl[name] = hosmer_lemeshow(s["target"], s["pd"])
    bands = pd.concat(rows, ignore_index=True)
    bands.to_csv(out / "calibration_bands.csv", index=False)

    # ---- benchmark (métricas ya registradas de cada run)
    bench = []
    for run in BENCHMARK:
        path = Path(cfg.paths.reports) / "metrics" / f"{run}.json"
        if path.exists():
            r = json.loads(path.read_text("utf-8"))
            bench.append({"run": run, "n_features": r["metrics"].get("n_features"),
                          **{k: r["metrics"].get(k) for k in KEYS}})  # fmt: skip
    pd.DataFrame(bench).to_csv(out / "benchmark.csv", index=False)

    summary = {
        "run": a.run,
        "hosmer_lemeshow": hl,
        "gini_drop_oof_to_oot_pp": float(100 * (disc["gini_auc"][0] - disc["gini_auc"][1])),
        "oot_grades_oe_outside_0_8_1_2": int(
            ((bands["sample"] == "OOT 77–91") & ~bands["oe"].between(0.8, 1.2)).sum()
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(disc.to_string(index=False), "\n")
        print(bands.to_string(index=False), "\n")
        print(pd.DataFrame(bench).to_string(index=False), "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
