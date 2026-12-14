"""Entrenamiento de extremo a extremo (scorecard) y tabla de estabilidad por lotes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from credit_risk.config import SelectionCfg, SplitCfg, StabilityCfg, load_config
from credit_risk.features.build import (
    FEATURE_LIST_VERSION,
    feature_list_path,
    min_window_weeks,
    stability_decisions,
)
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
            # booleana con nulos: pandas la lee como object (LightGBM no la acepta tal cual)
            "flag_b": pd.Series(rng.choice([True, False, None], n), dtype=object),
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
                    "models": tmp_path / "models",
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


def test_point_mass_clocks_drop_by_r2_without_overrides():
    """Los dos relojes que antes necesitaban override (ADR-007) caen por R2 solos:
    un recuento que es 0 en casi toda la referencia y un ``nunique`` que es siempre 1."""
    df = pl.from_pandas(_cases(40_000)).filter(pl.col("WEEK_NUM") <= 76)
    rng = np.random.default_rng(5)
    w = df["WEEK_NUM"].to_numpy()
    share = np.clip((w - 21) / 55, 0, 1)  # el historial aparece en la semana 21
    pos = np.where(rng.random(df.height) < 0.04 + 0.64 * share, rng.integers(1, 4, df.height), 0)
    nun = np.where(rng.random(df.height) < 0.30 * share, 2, 1)
    clocks = {
        "credit_bureau_a_2_closed_pmts_dpd_303P_n_groups_pos": pos.astype(float),
        "applprev_1_postype_4733339M_nunique": nun.astype(float),
    }
    df = df.with_columns(*(pl.Series(k, v) for k, v in clocks.items()))
    sources = {k: k.split("_pmts")[0].split("_postype")[0] for k in clocks}
    weeks = StabilityWeeks.from_last_dev(76, 20)
    sel, stab = SelectionCfg(), StabilityCfg()
    assert sel.overrides == {}
    rep = stability_report(lambda c: df, sources, weeks=weeks, stab=stab, sel=sel, batch_size=10)
    out = stability_decisions(rep, "gbdt", sel, stab, min_window_weeks(SplitCfg(), sel), 76)
    for d in out:
        assert (d.action, d.rule) == ("drop", "R2"), d


# --------------------------------------------------------------------- semana 3: LightGBM
SMALL_LGBM = {
    "name": "lgbm",
    "type": "gbdt",
    "params": {"objective": "binary", "learning_rate": 0.1, "num_leaves": 7,
               "min_child_samples": 50, "n_estimators": 300, "seed": 42, "n_jobs": 2,
               "verbose": -1},
    "early_stopping_rounds": 20,
    "monotone_constraints": "auto",
    "calibration": {"method": "sigmoid"},
    "tuning": {"n_trials": 2, "sample": 20_000, "fixed": {"learning_rate": 0.1},
               "space": {"num_leaves": ["int", 3, 15], "lambda_l2": ["log", 0.1, 10.0],
                         "min_child_samples": ["logint", 20, 200]}},
}  # fmt: skip


@pytest.fixture
def gbdt_project(project):
    cfg, _ = project
    flist = feature_list_path(cfg.paths.artifacts, "strict", "gbdt")
    reason = "review (fuga?): se conserva y se monitoriza; ablación de fuga en la semana 3"
    flist.write_text(
        json.dumps(
            {
                "version": FEATURE_LIST_VERSION,
                "features": ["x1", "x2", "noise", "flag_b"],
                "train_from_week": 10,
                "monotone_constraints": [1, -1, 0, 0],
                "decisions": [
                    {"feature": "x1", "action": "keep", "reason": ""},
                    {"feature": "x2", "action": "keep", "reason": ""},
                    {"feature": "noise", "action": "keep", "reason": reason},
                    {"feature": "flag_b", "action": "keep", "reason": ""},
                ],
            }
        )
    )
    path = cfg.paths.artifacts / "model_lgbm.yaml"
    path.write_text(yaml.safe_dump(SMALL_LGBM))
    return cfg, path


def test_train_lgbm_with_auto_monotone_constraints(gbdt_project):
    cfg, model_path = gbdt_project
    m = train(cfg, model_path)
    report = json.loads((cfg.paths.reports / "metrics" / "lgbm_strict.json").read_text("utf-8"))
    # el vector del artefacto llega al modelo: solo las variables con restricción
    assert report["monotone_constraints"] == {"x1": 1, "x2": -1}
    assert report["final_model"]["train_weeks"] == "10-66"
    # modelo, calibrador y predicciones por caso guardados para el análisis (semana 4)
    from credit_risk.models.train import load_run

    bundle, preds = load_run(cfg, "lgbm_strict")
    assert bundle["features"] == ["x1", "x2", "noise", "flag_b"]
    assert set(preds["sample"]) == {"calibration", "oot"}
    assert preds.loc[preds["sample"] == "oot", "WEEK_NUM"].min() == 77
    assert preds[["score", "pd"]].notna().all().all()
    assert report["final_model"]["n_estimators"] == int(
        np.mean([f["best_iteration"] for f in report["folds"]])
    )
    assert m["oot_auc"] > 0.7 and m["oot_oe"] == pytest.approx(1.0, abs=0.15)


def test_lgbm_prediction_is_monotone_in_constrained_features(gbdt_project):
    from credit_risk.models.gbdt import fit_lgbm_fixed

    df = _cases(20_000)
    params = SMALL_LGBM["params"]
    model = fit_lgbm_fixed(df[["x1", "x2", "noise"]], df["target"], params, {"x1": 1}, 100)
    grid = pd.DataFrame({"x1": np.linspace(-3, 3, 50), "x2": 0.0, "noise": 0.0})
    p = model.predict_proba(grid)[:, 1]
    assert np.all(np.diff(p) >= -1e-12)


def test_tune_logs_trials_and_writes_tuned_config(gbdt_project, tmp_path):
    from credit_risk.models.tune import tune, write_tuned_config

    cfg, model_path = gbdt_project
    res = tune(cfg, model_path)
    assert res["n_trials"] == 2 and res["train_from_week"] == 10
    assert res["best_params"]["learning_rate"] == 0.1
    assert {"num_leaves", "lambda_l2"} <= res["best_params"].keys()
    assert isinstance(res["best_params"]["min_child_samples"], int)
    done = [t for t in res["trials"] if t["state"] == "complete"]
    assert res["best_value"] == max(t["metrics"]["oof_stability"] for t in done)
    out = write_tuned_config(res, model_path, tmp_path / "tuned.yaml")
    tuned = yaml.safe_load(out.read_text("utf-8"))
    assert "tuning" not in tuned and tuned["name"] == "lgbm_tuned"
    assert tuned["monotone_constraints"] == "auto"
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.mlflow_uri)
    runs = mlflow.search_runs(experiment_names=[cfg.tracking.experiment])
    assert len(runs) == 3  # padre + un run anidado por trial
    with pytest.raises(ValueError, match="50"):
        tune(cfg, model_path, n_trials=51)


def test_ablation_follows_preregistered_rule(gbdt_project, tmp_path):
    from credit_risk.models.ablation import ablate, decide, resolve_block

    cfg, model_path = gbdt_project
    feats = ["x1", "x2", "noise", "flag_b"]
    assert resolve_block(cfg, "gbdt", ["@lag_suspects"], feats) == ["noise"]
    assert decide(0.004, 0.005).startswith("fuera")
    assert decide(0.005, 0.005).startswith("champion sin el bloque")
    proto = tmp_path / "ablation.yaml"
    proto.write_text(
        yaml.safe_dump(
            {
                "threshold": 0.005,
                "blocks": [
                    {"name": "suspects", "exclude": ["@lag_suspects"]},
                    {"name": "absent", "exclude": ["tax_registry_*"]},
                    {"name": "signal", "exclude": ["x1"]},
                ],
            }
        )
    )
    res = ablate(cfg, model_path, proto)
    b = {r["block"]: r for r in res["blocks"]}
    assert b["absent"]["cost"] == 0 and "no está en el modelo" in b["absent"]["decision"]
    # coste = estabilidad OOT de la referencia − sin el bloque; la decisión sigue la regla
    ref = res["reference"]["oot_stability"]
    assert b["signal"]["cost"] == pytest.approx(ref - b["signal"]["oot_stability"])
    assert b["signal"]["decision"] == decide(b["signal"]["cost"], 0.005)
    # quitar la variable con señal hunde la discriminación
    assert b["signal"]["oot_mean_gini"] < res["reference"]["oot_mean_gini"] - 0.1
    assert b["suspects"]["features"] == ["noise"]
    # el informe de la variante solo cita restricciones de variables del modelo
    sig = json.loads(
        (cfg.paths.reports / "metrics" / "ablation_signal_lgbm_strict.json").read_text("utf-8")
    )
    assert sig["monotone_constraints"] == {"x2": -1}


def test_champion_config_excludes_lag_suspects_and_patterns(gbdt_project, tmp_path):
    """El champion se define en su config (``exclude``), no con flags a mano."""
    cfg, model_path = gbdt_project
    mcfg = yaml.safe_load(model_path.read_text("utf-8")) | {
        "name": "champ",
        "exclude": ["@lag_suspects", "flag_*"],
    }
    path = tmp_path / "champ.yaml"
    path.write_text(yaml.safe_dump(mcfg))
    m = train(cfg, path)
    report = json.loads((cfg.paths.reports / "metrics" / "champ_strict.json").read_text("utf-8"))
    assert sorted(report["excluded"]["features"]) == ["flag_b", "noise"]
    assert m["n_features"] == 2


def test_exclude_pattern_that_matches_nothing_fails(gbdt_project):
    """Un patrón sin coincidencias (errata, '\\r' de un fichero) no da un run idéntico en silencio,
    aunque otros patrones sí coincidan."""
    cfg, model_path = gbdt_project
    with pytest.raises(ValueError, match="sin coincidencias"):
        train(cfg, model_path, exclude=("noise", "x1\r"))
    with pytest.raises(ValueError, match="no_existe"):
        train(cfg, model_path, exclude=("no_existe",))


def test_check_monotone_flags_violations_only_without_constraints(gbdt_project):
    from credit_risk.models.gbdt import check_monotone, fit_lgbm_fixed

    df = _cases(20_000)
    feats, y = df[["x1", "x2", "noise"]], df["target"]
    # x1 con forma de U débil: sin restricción, el árbol la sigue y hay filas con violación
    y = (y | (np.abs(df["x1"]) > 2.2)).astype(int)
    p = SMALL_LGBM["params"]
    free = fit_lgbm_fixed(feats, y, p, None, 150)
    cons = {"x1": 1, "x2": -1}
    mono = fit_lgbm_fixed(feats, y, p, cons, 150)
    sample = feats.sample(300, random_state=0)
    assert check_monotone(mono, sample, cons)["violations"].sum() == 0
    assert check_monotone(free, sample, {"x1": 1})["violations"].iloc[0] > 0


def test_monotone_method_is_not_advanced(gbdt_project):
    """ "advanced" e "intermediate" violaban restricciones del champion (ADR-009): solo "basic"."""
    from credit_risk.models.gbdt import MONOTONE_METHOD, fit_lgbm_fixed

    df = _cases(5_000)
    model = fit_lgbm_fixed(df[["x1", "x2"]], df["target"], SMALL_LGBM["params"], {"x1": 1}, 20)
    assert MONOTONE_METHOD == "basic"
    assert model.get_params()["monotone_constraints_method"] == MONOTONE_METHOD


def test_register_with_alias_and_pyfunc_returns_calibrated_pd(gbdt_project):
    """ADR-010: la versión registrada devuelve la PD calibrada del bundle; idempotente."""
    import mlflow

    from credit_risk.models.registry import register_run
    from credit_risk.models.train import load_run, load_training_frame

    cfg, model_path = gbdt_project
    train(cfg, model_path)
    v1 = register_run(cfg, "lgbm_strict", "champion", {"compliance": "approved"}, "test")
    assert register_run(cfg, "lgbm_strict", "champion") == v1  # mismo run: no duplica

    mlflow.set_tracking_uri(cfg.tracking.mlflow_uri)
    name = cfg.tracking.registered_model
    mv = mlflow.MlflowClient().get_model_version_by_alias(name, "champion")
    assert mv.tags["role"] == "champion" and mv.tags["compliance"] == "approved"
    loaded = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    bundle, preds = load_run(cfg, "lgbm_strict")
    oot = preds[preds["sample"] == "oot"].head(200)
    x = load_training_frame(cfg, bundle["features"]).set_index("case_id").loc[oot["case_id"]]
    np.testing.assert_allclose(loaded.predict(x[bundle["features"]]), oot["pd"], rtol=1e-6)


def test_promotion_rule_governance_before_metrics():
    from credit_risk.models.registry import Candidate, promotion_check

    champ = Candidate("champ", oot_stability=0.666, oof_stability=0.614, oot_ece=0.003)
    good = Candidate(
        "good", oot_stability=0.675, oof_stability=0.615, oot_ece=0.003, weeks_in_shadow=6
    )
    assert promotion_check(champ, good) == (True, [])
    # gana en métrica pero tiene sospechosas de fuga: bloqueado (el challenger de ADR-008)
    leaky = Candidate("leaky", 0.673, 0.622, 0.003, leakage_suspects=21, weeks_in_shadow=6)
    ok, why = promotion_check(champ, leaky)
    assert not ok and any("fuga" in r for r in why)
    # sin edad: pendiente de cumplimiento y peor en estabilidad
    no_age = Candidate("no_age", 0.645, 0.598, 0.003, compliance="pending", weeks_in_shadow=6)
    ok, why = promotion_check(champ, no_age)
    assert not ok and any("cumplimiento" in r for r in why) and any("ganancia" in r for r in why)
    # ganancia dentro del ruido o sin sombra suficiente: no
    assert not promotion_check(champ, Candidate("tiny", 0.668, 0.615, 0.003, weeks_in_shadow=6))[0]
    assert not promotion_check(champ, Candidate("new", 0.690, 0.630, 0.003, weeks_in_shadow=1))[0]
    sexy = Candidate("s", 0.690, 0.630, 0.003, protected_features=["sex_738L"], weeks_in_shadow=6)
    assert not promotion_check(champ, sexy)[0]


def test_portable_model_reproduces_bundle_pd(gbdt_project, tmp_path):
    """Kaggle: booster en texto + Platt en JSON dan la misma PD que el bundle."""
    from credit_risk.models.portable import PortableModel, export_portable
    from credit_risk.models.train import load_run, load_training_frame

    cfg, model_path = gbdt_project
    train(cfg, model_path)
    out = export_portable(cfg, "lgbm_strict", tmp_path / "portable")
    model = PortableModel.load(out)
    bundle, preds = load_run(cfg, "lgbm_strict")
    oot = preds[preds["sample"] == "oot"].head(500)
    raw = pd.read_parquet(features_path(cfg, "train")).set_index("case_id").loc[oot["case_id"]]
    # el dataset crudo trae la booleana como object: el modelo portable la convierte igual
    assert raw["flag_b"].dtype == object
    np.testing.assert_allclose(model.predict_pd(raw), oot["pd"], rtol=1e-6)
    x = load_training_frame(cfg, bundle["features"]).set_index("case_id").loc[oot["case_id"]]
    np.testing.assert_allclose(model.predict_raw(x), oot["score"], rtol=1e-6)
    assert model.meta["features"] == bundle["features"]
    # control fail-loud: el perfil viaja con el modelo; el OOT pasa, una columna perdida no
    from credit_risk.monitoring.input_checks import InputDriftError

    assert model.meta["leakage_mode"] == "strict"
    assert set(model.meta["input_check"]["null_profile"]) == set(bundle["features"])
    model.check_inputs(raw)
    with pytest.raises(InputDriftError, match="x1"):
        model.check_inputs(raw.assign(x1=np.nan))
