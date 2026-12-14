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

Al final compara lo regenerado con lo versionado en git (``HEAD``), con tolerancia:

- listas de variables: como mucho ``--max-feature-diff`` (1) variable de diferencia por lista;
- estabilidad OOT de cada run: ``|Δ| <= --tol`` (0,001). El resto de métricas OOF/OOT se
  muestran como información, sin decidir el resultado.

Por qué con tolerancia y no bit a bit: la reproducción no es determinista en el orden de filas.
Polars en modo streaming no garantiza el orden, así que la submuestra posicional del filtro de
redundancia (R5) cambia. Una variable que está en el umbral (|ρ| ≈ 0,90) puede entrar o salir.
LightGBM con submuestreo de filas y columnas depende del orden de filas del dataset de
entrenamiento. Observado: 1 variable distinta en R5 y Δ 0,0008 en la estabilidad OOT del
champion con las listas versionadas. Hacerlo determinista (orden por ``case_id``) queda como
trabajo futuro (README).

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
GATE = "oot_stability"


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


def compare(tol: float, max_feature_diff: int) -> bool:
    ok = True
    print(f"\n=== Listas de variables (tolerancia {max_feature_diff} variable)")
    for f in sorted(Path("artifacts").glob("features_*.json")):
        old = git_show(f.as_posix())
        if old is None:
            print(f"  (nuevo) {f.name}")
            continue
        a = set(json.loads(old)["features"])
        b = set(json.loads(f.read_text(encoding="utf-8"))["features"])
        n = len(a ^ b)
        ok &= n <= max_feature_diff
        tag = "igual " if n == 0 else ("≈     " if n <= max_feature_diff else "DISTINTA")
        detail = "".join(f" -{v}" for v in sorted(a - b)) + "".join(f" +{v}" for v in sorted(b - a))
        print(f"  {tag} {f.name}: {n} distinta(s){detail}")
    print(f"\n=== Estabilidad OOT (tolerancia {tol:g}); resto de métricas, informativo")
    for f in sorted(Path("reports/metrics").glob("*.json")):
        old = git_show(f.as_posix())
        if old is None:
            print(f"  (nuevo) {f.name}")
            continue
        a, b = json.loads(old).get("metrics", {}), json.loads(f.read_text("utf-8")).get("metrics")
        if not a or not b:
            continue
        diffs = {k: abs(a[k] - b[k]) for k in METRICS if k in a and k in b}
        gate = diffs.get(GATE, 0.0)
        ok &= gate <= tol
        tag = "igual " if gate == 0 else ("≈     " if gate <= tol else "DISTINTA")
        rest = max((v for k, v in diffs.items() if k != GATE), default=0.0)
        print(f"  {tag} {f.name}: |Δ {GATE}| = {gate:.2e} (resto, máx |Δ| = {rest:.2e})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STEPS])
    ap.add_argument("--with-tune", action="store_true")
    ap.add_argument("--with-ablation", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--max-feature-diff", type=int, default=1)
    ap.add_argument("--log", default="reports/reproduce.log")
    a = ap.parse_args()
    if not Path("data/raw/parquet_files/train").is_dir():
        sys.exit("faltan los datos: credit-risk download (credenciales de Kaggle)")
    t0 = time.time()
    if not a.compare_only:
        run_steps(a.start, a.with_tune, a.with_ablation, Path(a.log))
    ok = compare(a.tol, a.max_feature_diff)
    verdict = "REPRODUCIDO (dentro de tolerancia)" if ok else "DIFERENCIAS"
    print(f"\n{verdict} en {(time.time() - t0) / 60:.0f} min")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
