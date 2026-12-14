"""Reproducción desde cero: datos crudos → todos los resultados versionados del repo.

    python scripts/reproduce.py                  # todo, salvo tuning y ablación
    python scripts/reproduce.py --with-tune --with-ablation
    python scripts/reproduce.py --compare-only   # solo compara con lo versionado en git
    python scripts/reproduce.py --from train     # retoma desde un paso

Requisitos: entorno instalado (``pip install -e ".[dev,gbdt,serving,tracking,explain,viz]"``)
y los datos crudos en ``data/raw/`` (``credit-risk download``, con credenciales de Kaggle; nunca
se suben al repo).

Por qué un script y no solo el Makefile: en Windows no hay ``make``, y el orden de los pasos
importa. ``select`` necesita ``reports/feature_stability.csv``, que sale del notebook 02. El
run ``competition`` necesita su propio dataset de variables.

Al final compara las métricas regeneradas con las versionadas en git (``HEAD``):

- listas de variables (SHA-256 del artefacto);
- métricas OOF/OOT de cada run.

LightGBM y Optuna con semilla fija y ``n_jobs`` fijo son deterministas en la misma máquina.
Entre máquinas pueden cambiar decimales lejanos (orden de sumas en coma flotante), así que se
compara con tolerancia y se informa de la diferencia máxima.

``--with-tune`` reejecuta Optuna (horas); sin él, se usa ``configs/model_lgbm_tuned.yaml``,
versionado. ``--with-ablation`` reejecuta la ablación pre-registrada (6 entrenamientos).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
CLI = [PY, "-m", "credit_risk.cli"]
NB = [PY, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
      "--ExecutePreprocessor.timeout=7200"]  # fmt: skip
TOP5 = [
    "annuity_780A",
    "credit_bureau_a_1_numberofcontrsvalue_358L_max",
    "credit_bureau_a_1_dpdmaxdateyear_596T_months_mean",
    "person_1_birth_259D_days_max",
    "mobilephncnt_593L",
]
TRAIN = "--config configs/base.yaml train --model"

STEPS: list[tuple[str, list[list[str]]]] = [
    ("features", [[*CLI, "features"]]),
    ("eda", [[*NB, "notebooks/01_eda.ipynb"], [*NB, "notebooks/02_temporal_drift.ipynb"]]),
    ("stability", [[*CLI, "stability"]]),
    ("select", [[*CLI, "select-features"]]),
    ("tune", [[*CLI, "tune", "--model", "configs/model_lgbm.yaml"]]),
    (
        "train",
        [
            [*CLI, "train", "--model", "configs/model_scorecard.yaml"],
            [*CLI, "train", "--model", "configs/model_scorecard_unconstrained.yaml"],
            [*CLI, "train", "--model", "configs/model_lgbm.yaml"],
            [*CLI, "train", "--model", "configs/model_lgbm_tuned.yaml"],
            [*CLI, "train", "--model", "configs/model_lgbm_tuned_nomono.yaml"],
            [*CLI, "train", "--model", "configs/model_lgbm_champion.yaml"],
            [
                *CLI,
                "train",
                "--model",
                "configs/model_lgbm_champion.yaml",
                "--exclude",
                "*birth*",
                "--run-name",
                "lgbm_champion_no_age_strict",
            ],
            [
                *CLI,
                "train",
                "--model",
                "configs/model_lgbm_champion.yaml",
                *[a for f in TOP5 for a in ("--exclude", f)],
                "--run-name",
                "lgbm_champion_minus_top5_strict",
            ],
        ],
    ),  # fmt: skip
    (
        "competition",
        [
            [*CLI, "features", "--leakage-mode", "competition"],
            [
                *CLI,
                "train",
                "--model",
                "configs/model_lgbm_champion.yaml",
                "--leakage-mode",
                "competition",
                "--feature-list",
                "artifacts/features_strict_gbdt.json",
                "--run-name",
                "lgbm_champion_competition",
            ],
        ],
    ),  # fmt: skip
    ("ablate", [[*CLI, "ablate", "--model", "configs/model_lgbm_tuned.yaml"]]),
    (
        "monitoring",
        [
            [*CLI, "evaluate", "--run", r]
            for r in ("lgbm_champion_strict", "lgbm_tuned_strict", "lgbm_champion_no_age_strict")
        ],
    ),  # fmt: skip
    ("register", [[*CLI, "register"]]),
    (
        "notebooks",
        [
            [*NB, f"notebooks/{n}.ipynb"]
            for n in ("05_explainability", "06_fairness", "07_strategy")
        ],
    ),  # fmt: skip
    ("validation", [[PY, "scripts/validation_tests.py"]]),
    ("serving", [[*CLI, "export-serving", "--alias", "champion", "--out", "serving_model"]]),
]
METRICS = ["oof_auc", "oof_stability", "oot_auc", "oot_mean_gini", "oot_slope",
           "oot_stability", "oot_ece", "oot_oe"]  # fmt: skip


def run_steps(start: str | None, tune: bool, ablation: bool, log: Path) -> None:
    names = [s for s, _ in STEPS]
    skip = ({"tune"} if not tune else set()) | ({"ablate"} if not ablation else set())
    first = names.index(start) if start else 0
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    with log.open("a", encoding="utf-8") as fh:
        for name, cmds in STEPS[first:]:
            if name in skip:
                print(f"[{name}] omitido")
                continue
            for cmd in cmds:
                t0 = time.time()
                print(f"[{name}] {' '.join(cmd[1:])}", flush=True)
                fh.write(f"\n$ {' '.join(cmd)}\n")
                fh.flush()
                r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
                print(f"    {time.time() - t0:.0f} s, código {r.returncode}", flush=True)
                if r.returncode:
                    sys.exit(f"falló [{name}]: ver {log}")


def git_show(path: str) -> str | None:
    r = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True)
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def compare(tol: float) -> bool:
    ok = True
    print("\n=== Listas de variables (artefactos)")
    for f in sorted(Path("artifacts").glob("features_*.json")):
        old = git_show(f.as_posix())
        same = (
            old is not None
            and json.loads(old)["features"] == json.loads(f.read_text(encoding="utf-8"))["features"]
        )
        ok &= same
        print(f"  {'igual ' if same else 'DISTINTA'} {f.name}")
    print(f"\n=== Métricas (tolerancia {tol:g})")
    for f in sorted(Path("reports/metrics").glob("*.json")):
        old = git_show(f.as_posix())
        if old is None:
            print(f"  (nuevo) {f.name}")
            continue
        a, b = json.loads(old).get("metrics", {}), json.loads(f.read_text("utf-8")).get("metrics")
        if not a or not b:
            continue
        diffs = {k: abs(a[k] - b[k]) for k in METRICS if k in a and k in b}
        worst = max(diffs.values(), default=0.0)
        ok &= worst <= tol
        tag = "igual " if worst == 0 else ("≈     " if worst <= tol else "DISTINTA")
        print(f"  {tag} {f.name}: máx |Δ| = {worst:.2e}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STEPS])
    ap.add_argument("--with-tune", action="store_true")
    ap.add_argument("--with-ablation", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--log", default="reports/reproduce.log")
    a = ap.parse_args()
    if not Path("data/raw/parquet_files/train").is_dir():
        sys.exit("faltan los datos: credit-risk download (credenciales de Kaggle)")
    t0 = time.time()
    if not a.compare_only:
        run_steps(a.start, a.with_tune, a.with_ablation, Path(a.log))
    ok = compare(a.tol)
    print(f"\n{'REPRODUCIDO' if ok else 'DIFERENCIAS'} en {(time.time() - t0) / 60:.0f} min")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
