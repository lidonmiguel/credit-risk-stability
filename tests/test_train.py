"""Entrenamiento de extremo a extremo (scorecard) y tabla de estabilidad por lotes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from credit_risk.config import SelectionCfg, StabilityCfg, load_config
from credit_risk.features.build import FEATURE_LIST_VERSION, feature_list_path
from credit_risk.models.train import features_path, train
from credit_risk.monitoring.report import (
    STABILITY_COLUMNS,
    StabilityWeeks,
    feature_sources,
    stability_report,
)


def _cases(n: int = 40_000, seed: int = 0) -> pd.DataFrame:
    """92 semanas; x1 sube el riesgo y x2 lo baja. La tasa base cae a la mitad desde la
    semana 69 (cambio de prior, como el post-COVID): la discriminación no cambia."""
    rng = np.random.default_rng(seed)
    week = rng.integers(0, 92, n)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    logit = -3.0 + 0.9 * x1 - 0.6 * x2 - np.log(2) * (week >= 69)
    return pd.DataFrame(
        {
            "case_id": np.arange(n),
            "WEEK_NUM": week,
            "target": rng.binomial(1, 1 / (1 + np.exp(-logit))),
            "x1": x1.astype("float32"),
            "x2": x2,
            "noise": rng.normal(size=n),
            "unlisted": rng.normal(size=n),  # en el dataset pero no en el artefacto
        }
    )


@pytest.fixture
def project(tmp_path):
    cfg = load_config("configs/base.yaml")
    cfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "processed": tmp_path / "processed",
                    "artifacts": tmp_path / "artifacts",
                    "reports": tmp_path / "reports",
                }
            ),
            "tracking": cfg.tracking.model_copy(
                update={
                    "mlflow_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
                    "artifact_location": str(tmp_path / "mlartifacts"),
                }
            ),
        }
    )
    ds = features_path(cfg, "train")
    ds.mkdir(parents=True)
    df = _cases()
    for k in range(2):  # dataset por partes, como `credit-risk features`
        df[df["case_id"] % 2 == k].to_parquet(ds / f"part-{k:03d}.parquet")
    flist = feature_list_path(cfg.paths.artifacts, "strict", "scorecard")
    flist.parent.mkdir(parents=True)
    flist.write_text(
        json.dumps(
            {
                "version": FEATURE_LIST_VERSION,
                "features": ["x1", "x2", "noise"],
                "train_from_week": 10,
            }
        )
    )
    model_cfg = yaml.safe_load(Path("configs/model_scorecard.yaml").read_text(encoding="utf-8"))
    model_path = tmp_path / "model_scorecard.yaml"
    model_path.write_text(yaml.safe_dump(model_cfg))
    return cfg, model_path


def test_train_scorecard_end_to_end(project):
    cfg, model_path = project
    m = train(cfg, model_path)
    # solo las columnas del artefacto; folds desde train_from_week
    assert m["n_features"] == 3 and m["train_from_week"] == 10
    report = json.loads(
        (cfg.paths.reports / "metrics" / "scorecard_strict.json").read_text("utf-8")
    )
    assert report["folds"][0]["train_weeks"].startswith("10-")
    assert [f["valid_weeks"] for f in report["folds"]][-1] == "67-76"
    # modelo final 10–66 (embargo 67–68) y calibrador con SUS scores en 69–76 (ADR-007)
    assert report["final_model"]["train_weeks"] == "10-66"
    assert report["calibration"]["method"] == "sigmoid"
    assert set(report["calibration"]["params"]) == {"intercept", "slope"}
    # scorecard publicable: todos los coeficientes con el signo esperado (negativo sobre WoE)
    assert all(c["coef"] < 0 for c in report["coefficients"])
    assert {c["feature"] for c in report["coefficients"]} <= {"x1", "x2", "noise"}
    # señal real en OOF y OOT; la métrica oficial con sus componentes
    assert m["oof_auc"] > 0.7 and m["oot_auc"] > 0.7
    assert {"oot_stability", "oot_mean_gini", "oot_slope", "oot_resid_std"} <= m.keys()
    # el prior cae en la semana 69: sin recalibrar, la PD sobreestima en el OOT (O/E < 1);
    # recalibrada en 69–76, O/E ≈ 1 y el ECE baja
    assert m["oot_raw_oe"] < 0.8
    assert m["oot_oe"] == pytest.approx(1.0, abs=0.15)
    assert m["oot_ece"] < m["oot_raw_ece"]
    assert m["n_calibration"] > 0
    assert len(report["weekly_gini_oot"]) == 15
    # run registrado en MLflow con parámetros, métricas y artefactos
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.mlflow_uri)
    runs = mlflow.search_runs(experiment_names=[cfg.tracking.experiment])
    assert len(runs) == 1 and runs.loc[0, "params.train_from_week"] == "10"
    assert runs.loc[0, "metrics.oot_stability"] == pytest.approx(m["oot_stability"])
    arts = {a.path for a in mlflow.MlflowClient().list_artifacts(runs.loc[0, "run_id"])}
    assert {"features_strict_scorecard.json", "scorecard_strict.json"} <= arts


def test_train_requires_feature_artifact(project):
    cfg, model_path = project
    feature_list_path(cfg.paths.artifacts, "strict", "scorecard").unlink()
    with pytest.raises(FileNotFoundError, match="select-features"):
        train(cfg, model_path)


# --------------------------------------------------------------------------- estabilidad
def test_stability_report_in_batches_matches_single_pass():
    df = pl.from_pandas(_cases(20_000)).filter(pl.col("WEEK_NUM") <= 76)
    rng = np.random.default_rng(1)
    # fuente que aparece en la semana 40 (R4) y variable con deriva de valores (R2)
    df = df.with_columns(
        pl.when(pl.col("WEEK_NUM") >= 40).then(pl.col("x1")).otherwise(None).alias("t_late"),
        (pl.col("noise") + pl.col("WEEK_NUM") / 10).alias("t_drift"),
        pl.Series("t_x2", df["x2"].to_numpy() + rng.normal(scale=0.1, size=df.height)),
    )
    sources = {"t_late": "t", "t_drift": "t", "t_x2": "t"}
    weeks = StabilityWeeks.from_last_dev(76, 20)
    calls = []

    def read(cols):
        calls.append(cols)
        return df.select("WEEK_NUM", "target", *cols)

    kw = {"weeks": weeks, "stab": StabilityCfg(), "sel": SelectionCfg()}
    batched = stability_report(read, sources, batch_size=2, **kw)
    single = stability_report(lambda c: df, sources, batch_size=10, **kw)
    assert len(calls) == 2 and batched.columns == STABILITY_COLUMNS
    # mismo resultado que en una sola pasada (salvo el redondeo del orden de las sumas)
    assert_frame_equal(batched.sort("feature"), single.sort("feature"), rel_tol=1e-9)
    row = {r["feature"]: r for r in batched.iter_rows(named=True)}
    assert row["t_late"]["appears"] and row["t_late"]["onset_week"] == 40
    assert row["t_drift"]["flag"] == "drop" and row["t_x2"]["flag"] == "keep"
    assert set(batched["source"]) == {"t"}


def test_feature_sources_prefers_longest_table_name():
    cols = ["credit_bureau_a_2_active_n_groups", "credit_bureau_a_1_x_max", "static_col", "case_id"]
    tables = ["credit_bureau_a_1", "credit_bureau_a_2_active", "credit_bureau_a_2_closed"]
    assert feature_sources(cols, tables) == {
        "credit_bureau_a_2_active_n_groups": "credit_bureau_a_2_active",
        "credit_bureau_a_1_x_max": "credit_bureau_a_1",
    }
