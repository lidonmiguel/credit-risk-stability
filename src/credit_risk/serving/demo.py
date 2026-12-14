"""Modelo de demostración sintético, de extremo a extremo con el pipeline real.

Sirve para probar la API y la imagen Docker sin los datos de Kaggle, que no se suben nunca
(tampoco a CI). No es un atajo: recorre los mismos pasos que el modelo real.

1. Tablas crudas sintéticas con el contrato de ``artifacts/schema.json`` (``static_0``,
   ``person_1``, ``credit_bureau_a_1``; el resto, vacías).
2. ``cli.build_features``: misma política anti-fuga, mismos agregados.
3. ``models.train.train`` con restricciones de monotonía y calibración Platt.
4. ``models.registry.register_run`` con el alias ``champion`` en un MLflow local.
5. ``serving.package.export_serving``: el paquete que carga la API.

El riesgo sintético sube con la anualidad y con los días de mora del buró, y baja con la
edad y los ingresos.
"""

from __future__ import annotations

import contextlib
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from credit_risk.config import Config, load_config
from credit_risk.data.load import load_schema
from credit_risk.serving.rawio import write_split

RUN = "demo_lgbm_strict"
FEATURES = [
    "annuity_780A",
    "credamount_770A",
    "person_1_birth_259D_days_max",
    "person_1_mainoccupationinc_384A_max",
    "credit_bureau_a_1_dpdmax_139P_max",
]
MONOTONE = [
    1,
    0,
    -1,
    -1,
    1,
]  # edad en días (decisión − nacimiento): más días = mayor = menos riesgo
MODEL = {
    "name": "demo_lgbm",
    "type": "gbdt",
    "params": {"objective": "binary", "learning_rate": 0.1, "num_leaves": 7,
               "min_child_samples": 50, "n_estimators": 200, "seed": 42, "n_jobs": 2,
               "verbose": -1},
    "early_stopping_rounds": 20,
    "monotone_constraints": "auto",
    "calibration": {"method": "sigmoid"},
}  # fmt: skip
START = date(2019, 1, 7)


def demo_config(root: Path, base_config: str | Path = "configs/base.yaml") -> Config:
    cfg = load_config(base_config)
    paths = cfg.paths.model_copy(
        update={
            "raw": root / "raw",
            "processed": root / "processed",
            "artifacts": root / "artifacts",
            "reports": root / "reports",
            "models": root / "models",
        }
    )
    tracking = cfg.tracking.model_copy(
        update={
            "mlflow_uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
            "artifact_location": str(root / "mlartifacts"),
        }
    )
    data = cfg.data.model_copy(update={"definitions_path": root / "no-definitions.csv"})
    return cfg.model_copy(update={"paths": paths, "tracking": tracking, "data": data})


def synthetic_tables(n: int, seed: int = 0) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    rng = np.random.default_rng(seed)
    case = np.arange(n)
    week = rng.integers(0, 92, n)
    decided = [START + timedelta(weeks=int(w), days=int(d)) for w, d in
               zip(week, rng.integers(0, 7, n), strict=True)]  # fmt: skip
    age = rng.uniform(21, 70, n)
    income = rng.lognormal(10.5, 0.5, n)
    annuity = rng.lognormal(8.5, 0.5, n)
    n_bureau = rng.integers(0, 4, n)
    dpd_case = rng.exponential(5, n) * (n_bureau > 0)
    logit = (-3.5 + 2.0 * np.log(annuity / 5000) - 0.06 * (age - 40)
             - 1.0 * np.log(income / 36000) + 0.12 * dpd_case)  # fmt: skip
    target = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    base = pl.DataFrame(
        {
            "case_id": case,
            "date_decision": decided,
            "MONTH": [d.year * 100 + d.month for d in decided],
            "WEEK_NUM": week,
            "target": target,
        }
    )
    static_0 = pl.DataFrame(
        {"case_id": case, "annuity_780A": annuity, "credamount_770A": annuity * 30}
    )
    person_1 = pl.DataFrame(
        {
            "case_id": case,
            "num_group1": np.zeros(n, dtype=np.int64),
            "birth_259D": [
                d - timedelta(days=int(a * 365.25)) for d, a in zip(decided, age, strict=True)
            ],  # fmt: skip
            "mainoccupationinc_384A": income,
        }
    )
    rep = np.repeat(case, n_bureau)
    bureau = pl.DataFrame(
        {
            "case_id": rep,
            "num_group1": np.concatenate([np.arange(k) for k in n_bureau]).astype(np.int64),
            "dpdmax_139P": np.repeat(dpd_case, n_bureau) * rng.uniform(0.5, 1.0, len(rep)),
        }
    )
    return base, {"static_0": static_0, "person_1": person_1, "credit_bureau_a_1": bureau}


def request_for(case_id: int, base: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> dict:
    """Petición JSON de la API con los registros crudos de un caso."""
    row = base.filter(pl.col("case_id") == case_id)
    out: dict = {"case_id": case_id, "date_decision": str(row["date_decision"][0]), "tables": {}}
    for t, df in tables.items():
        recs = json.loads(df.filter(pl.col("case_id") == case_id).write_json())
        if recs:
            out["tables"][t] = recs
    return out


def build_demo(root: str | Path, n: int = 20_000, seed: int = 0, quiet: bool = True) -> Path:
    """Construye el modelo de demostración en ``root`` y devuelve el paquete de servicio.

    Deja también ``root/request.json`` (una petición válida) para las pruebas de la API.
    """
    from credit_risk.cli import build_features
    from credit_risk.features.build import FEATURE_LIST_VERSION, feature_list_path
    from credit_risk.models.registry import register_run
    from credit_risk.models.train import train
    from credit_risk.serving.package import export_serving

    root = Path(root).resolve()
    cfg = demo_config(root)
    schema = load_schema(cfg.paths.schema_path)
    base, tables = synthetic_tables(n, seed)
    write_split(cfg.paths.raw, "train", base, tables, schema)
    flist = feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, "gbdt")
    flist.parent.mkdir(parents=True, exist_ok=True)
    flist.write_text(
        json.dumps(
            {
                "version": FEATURE_LIST_VERSION,
                "features": FEATURES,
                "train_from_week": 10,
                "monotone_constraints": MONOTONE,
                "decisions": [{"feature": f, "action": "keep", "reason": ""} for f in FEATURES],
            }
        )
    )
    model_path = cfg.paths.artifacts / "model_demo.yaml"
    model_path.write_text(yaml.safe_dump(MODEL))
    sink = io.StringIO() if quiet else None
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        build_features(cfg, ["train"], batches=1)
        train(cfg, model_path, run_name=RUN)
        register_run(cfg, RUN, "champion", {"demo": "true"}, "Modelo sintético de demostración")
    pkg = export_serving(cfg, "champion", root / "serving_model")
    (root / "request.json").write_text(json.dumps(request_for(int(base["case_id"][0]), base,
                                                              tables), indent=1))  # fmt: skip
    return pkg


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Modelo de demostración para la API (sin datos)")
    ap.add_argument("--out", default="demo")
    ap.add_argument("--n", type=int, default=20_000)
    a = ap.parse_args()
    print(f"paquete de servicio: {build_demo(a.out, a.n)}")
