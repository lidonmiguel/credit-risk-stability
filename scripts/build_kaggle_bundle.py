"""Prepara el envío tardío a Kaggle (code competition): dataset privado + notebook.

Genera, en ``kaggle/build/`` (ignorado por git):

- ``dataset/``: el **dataset privado** que el notebook usa sin internet:
  - ``wheels/``: el paquete ``credit-risk`` y polars ≥ 2 para Linux (la imagen de Kaggle
    puede traer otra versión y el envío corre sin internet);
  - ``models/<run>/``: modelo portable (``booster.txt`` + ``model.json``), sin pickles;
  - ``configs/base.yaml`` y ``artifacts/schema.json`` (contrato de columnas + centinelas);
  - ``dataset-metadata.json``.
- ``kernel/``: ``submission.ipynb`` (copia de ``kaggle/submission.ipynb``) y
  ``kernel-metadata.json``, privado, sin internet y con la competición y el dataset como
  entradas.

No sube nada. Para publicar (privado) hacen falta dos comandos, que se ejecutan a mano:
``kaggle datasets create -p kaggle/build/dataset`` y ``kaggle kernels push -p kaggle/build/kernel``.
No se copian datos de la competición ni credenciales: el usuario de Kaggle se lee de la
configuración local solo para nombrar los recursos.

Uso: ``python scripts/build_kaggle_bundle.py [--runs lgbm_champion_strict lgbm_tuned_strict]``
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from credit_risk.config import load_config
from credit_risk.models.portable import export_portable

COMPETITION = "home-credit-credit-risk-model-stability"
DATASET_SLUG = "credit-risk-stability-models"
KERNEL_SLUG = "credit-risk-stability-submission"


def kaggle_username() -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api.get_config_value("username")


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    # competition: solo referencia en el leaderboard (ADR-005), nunca champion
    runs = ["lgbm_champion_strict", "lgbm_tuned_strict", "lgbm_champion_competition"]
    ap.add_argument("--runs", nargs="+", default=runs)
    ap.add_argument("--out", default="kaggle/build")
    ap.add_argument("--polars", default="2.2.0")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    ds, kernel = out / "dataset", out / "kernel"
    wheels = ds / "wheels"
    wheels.mkdir(parents=True)

    pip("wheel", ".", "--no-deps", "-q", "-w", str(wheels))
    shutil.rmtree("build", ignore_errors=True)  # directorio temporal de setuptools
    for pkg in (f"polars=={args.polars}", f"polars-runtime-32=={args.polars}"):
        pip(
            "download", pkg, "--no-deps", "-q", "-d", str(wheels), "--only-binary=:all:",
            "--platform", "manylinux_2_17_x86_64", "--python-version", "3.11",
        )  # fmt: skip
    for run in args.runs:
        export_portable(cfg, run, ds / "models" / run)
    (ds / "configs").mkdir()
    shutil.copy(args.config, ds / "configs" / "base.yaml")
    (ds / "artifacts").mkdir()
    shutil.copy(cfg.paths.schema_path, ds / "artifacts" / "schema.json")

    user = kaggle_username()
    (ds / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "credit-risk-stability models",
                "id": f"{user}/{DATASET_SLUG}",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
    )
    kernel.mkdir(parents=True)
    shutil.copy("kaggle/submission.ipynb", kernel / "submission.ipynb")
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{KERNEL_SLUG}",
                "title": KERNEL_SLUG,
                "code_file": "submission.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": False,
                "enable_internet": False,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": [COMPETITION],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    print("\n".join(files))


if __name__ == "__main__":
    main()
