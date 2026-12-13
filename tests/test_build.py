"""Reglas de selección de features R0–R7 (features.build, ADR-006)."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from credit_risk.config import (
    DataCfg,
    FeatureOverride,
    LeakageCfg,
    SelectionCfg,
    SplitCfg,
    StabilityCfg,
    load_config,
)
from credit_risk.features.build import (
    ForbiddenFeatureError,
    feature_list_path,
    is_protected,
    is_relative_time,
    load_feature_list,
    min_window_weeks,
    resolve_model_features,
    select_model_features,
    select_stable_features,
    stability_decisions,
    write_feature_list,
)
from credit_risk.models.train import calibration_mask

SEL, STAB, SPLIT = SelectionCfg(), StabilityCfg(), SplitCfg()
LAST_DEV = 76


def _row(feature, **kw):
    """Fila del informe de estabilidad: por defecto, una variable estable y con señal."""
    row = {
        "feature": feature,
        "source": "static_0",
        "flag": "keep",
        "reason": "",
        "gini_mean": 0.2,
        "gini_pos_share": 1.0,
        "psi_max": 0.05,
        "psi_mean": 0.02,
        "psi_value_mean": 0.02,
        "coverage_ref": 0.9,
        "coverage_last": 0.9,
        "calendar_rho": 0.1,
        "appears": False,
        "onset_week": 0,
        "overlap_weeks": 0,
        "log_or_marginal": None,
        "log_or_marginal_se": None,
        "log_or_within": None,
        "log_or_within_se": None,
        "retention": None,
    }
    return row | kw


def _decide(rows, model_type="gbdt", sel=SEL, stab_cfg=STAB):
    stab = pl.DataFrame(rows, infer_schema_length=None)
    window = min_window_weeks(SPLIT, sel)
    out = stability_decisions(stab, model_type, sel, stab_cfg, window, LAST_DEV)
    return {d.feature: d for d in out}


# --------------------------------------------------------------------------- R0
def test_r0_absolute_time_is_rejected():
    data, pol = DataCfg(), LeakageCfg(year_month_dates={"t": [("y_1T", "m_2T")]})
    df = pd.DataFrame({"case_id": [1], "WEEK_NUM": [0], "target": [0], "x_days": [3.0]})
    assert select_model_features(df, data, pol) == ["x_days"]
    with pytest.raises(ForbiddenFeatureError):
        select_model_features(df.assign(y_1T=[2020.0]), data, pol)


# --------------------------------------------------------------------------- R1
def test_r1_calendar_proxy_needs_trend_and_value_drift():
    out = _decide(
        [
            _row("campaign_days", calendar_rho=0.97, psi_value_mean=1.8),  # reloj
            _row("age_days", calendar_rho=0.1, psi_value_mean=0.01),  # edad: estable
            _row("tenure_days", calendar_rho=0.95, psi_value_mean=0.05),  # tendencia leve
            _row("amount_A", calendar_rho=0.99, psi_value_mean=2.0),  # no es *_days
        ]
    )
    assert (out["campaign_days"].action, out["campaign_days"].rule) == ("drop", "R1")
    assert out["age_days"].action == out["tenure_days"].action == "keep"
    # sin sufijo de días no es reloj: si sus valores derivan, lo descarta R2, no R1
    assert out["amount_A"].rule == "R2"


# --------------------------------------------------------------------------- R2
def test_r2_hard_drops_and_monitored_reviews():
    rows = [
        _row("leak", flag="review", reason="fuga?"),
        _row("gone", flag="drop", reason="fuente_desaparece,psi_mean"),
        _row("drift", flag="drop", reason="psi_mean,psi_max"),
        _row("spike", flag="review", reason="psi_max"),
        _row("decay", flag="review", reason="pierde_poder"),
        _row("ctrl", source="control"),  # diagnóstico del notebook: no es feature
        # PSI con nulos bajo (cobertura baja) pero valores que derivan: también drop
        _row("sparse_drift", flag="review", reason="psi_moderado", psi_mean=0.14,
             psi_value_mean=1.2, coverage_ref=0.1),
    ]  # fmt: skip
    out = _decide(rows)
    for f in ("gone", "drift", "sparse_drift"):
        assert (out[f].action, out[f].rule) == ("drop", "R2")
    assert out["spike"].action == out["decay"].action == "keep"
    assert "monitoriza" in out["decay"].reason
    assert "ctrl" not in out
    # Sospecha de fuga: review + ablación por defecto; drop si la config lo pide
    assert out["leak"].action == "keep" and "ablación" in out["leak"].reason
    strict = STAB.model_copy(update={"lag_suspect_action": "drop"})
    assert _decide(rows, stab_cfg=strict)["leak"].action == "drop"


# --------------------------------------------------------------------------- R3
def test_r3_signal_threshold_depends_on_model():
    rows = [
        _row("weak", flag="drop", reason="sin_señal", gini_mean=0.004),
        _row("flip", gini_mean=0.05, gini_pos_share=0.6),
    ]
    rows.append(_row("weak_drifty", flag="drop", reason="sin_señal,psi_max", gini_mean=0.004))
    sc, gb = _decide(rows, "scorecard"), _decide(rows, "gbdt")
    assert (sc["weak"].action, sc["weak"].rule) == ("drop", "R3")
    assert (sc["flip"].action, sc["flip"].rule) == ("drop", "R3")
    assert gb["weak"].action == gb["flip"].action == "keep"
    # GBDT: sin señal y con alarma de estabilidad no compensa el riesgo
    assert (gb["weak_drifty"].action, gb["weak_drifty"].rule) == ("drop", "R3")
    # Sin Gini estimable (casi sin casos informados) no hay evidencia: fuera en los dos
    blind = [_row("blind", gini_mean=None, gini_pos_share=None)]
    for m in ("scorecard", "gbdt"):
        assert _decide(blind, m)["blind"].action == "drop"


# --------------------------------------------------------------------------- R4
def test_r4_appearing_source_trains_from_onset_or_drops():
    window = min_window_weeks(SPLIT, SEL)
    assert window == SPLIT.n_folds * SPLIT.valid_weeks + SPLIT.gap_weeks + SPLIT.valid_weeks
    early = LAST_DEV - window + 1  # justo cabe la validación temporal
    app = {"reason": "cobertura", "appears": True}
    stab = pl.DataFrame(
        [
            _row("early", **app, onset_week=early, coverage_ref=0.2),
            _row("first", **app, onset_week=1),
            _row("late", **app, onset_week=72, coverage_ref=0.0),
            _row("useless", **app, onset_week=3, gini_mean=0.001),
        ],
        infer_schema_length=None,
    )
    res = select_stable_features(stab, None, "gbdt", SEL, STAB, SPLIT, LAST_DEV)
    d = {x.feature: x for x in res.decisions}
    assert (d["early"].action, d["early"].rule, d["early"].window_from) == ("keep", "R4", early)
    assert d["first"].action == "keep"
    assert (d["late"].action, d["late"].rule) == ("drop", "R4")
    # no se renuncia a semanas de entrenamiento por una variable sin señal (ni en GBDT)
    assert d["useless"].action == "drop"
    # el modelo se entrena desde la aparición más tardía de las conservadas
    assert res.train_from_week == early


def test_r4_coverage_change_needs_within_week_effect():
    cov = {"reason": "cobertura", "overlap_weeks": 50}
    out = _decide(
        [
            # el efecto se mantiene dentro de la semana → se acepta la ausencia como señal
            _row("real", **cov, log_or_marginal=0.6, log_or_marginal_se=0.05,
                 log_or_within=0.55, log_or_within_se=0.06),
            # protectora solo en marginal: dentro de la semana desaparece → reloj
            _row("clock", **cov, log_or_marginal=-0.5, log_or_marginal_se=0.05,
                 log_or_within=0.02, log_or_within_se=0.06),
            # sin efecto marginal: la ausencia es inocua
            _row("inert", **cov, log_or_marginal=0.03, log_or_marginal_se=0.05,
                 log_or_within=0.01, log_or_within_se=0.06),
            # pocas semanas con casos con y sin fuente: no se puede comprobar
            _row("thin", reason="cobertura", overlap_weeks=5),
        ]
    )  # fmt: skip
    assert out["real"].action == "keep" and out["real"].rule == "R4"
    assert out["clock"].action == "drop" and "reloj" in out["clock"].reason
    assert out["inert"].action == "keep"
    assert out["thin"].action == "drop"


# --------------------------------------------------------------------------- R5
def test_r5_keeps_best_gini_of_each_redundant_group():
    rng = np.random.default_rng(0)
    n = 5000
    z = rng.normal(size=n)
    dev = pl.DataFrame(
        {
            "a": z,
            "a_copy": z + rng.normal(0, 0.05, n),  # redundante con a
            "b": rng.normal(size=n),
            "spiky": z + rng.normal(0, 0.05, n),  # más Gini, pero con picos de PSI
        }
    )
    stab = pl.DataFrame(
        [
            _row("a", gini_mean=0.30),
            _row("a_copy", gini_mean=0.25),
            _row("b", gini_mean=0.10),
            _row("spiky", gini_mean=0.40, reason="psi_max", psi_max=0.5),
        ],
        infer_schema_length=None,
    )
    res = select_stable_features(stab, dev, "gbdt", SEL, STAB, SPLIT, LAST_DEV)
    d = {x.feature: x for x in res.decisions}
    assert res.features == ["a", "b"]
    assert d["a_copy"].rule == d["spiky"].rule == "R5"
    assert "redundante con a" in d["spiky"].reason  # se prefiere la estable aunque gane menos


# --------------------------------------------------------------------------- R6
def test_r6_artifact_roundtrip_and_train_consumption(tmp_path):
    stab = pl.DataFrame(
        [_row("a"), _row("b", flag="drop", reason="psi_mean"), _row("w", reason="cobertura",
         appears=True, onset_week=5)],
        infer_schema_length=None,
    )  # fmt: skip
    res = select_stable_features(stab, None, "scorecard", SEL, STAB, SPLIT, LAST_DEV)
    path = feature_list_path(tmp_path, "strict", "scorecard")
    assert path.name == "features_strict_scorecard.json"
    write_feature_list(res, path, {"stability_sha256": "abc"})
    payload = load_feature_list(path)
    assert payload["features"] == ["a", "w"] and payload["n_features"] == 2
    assert payload["train_from_week"] == 5
    assert {x["feature"]: x["rule"] for x in payload["decisions"]} == {
        "a": "R2",
        "b": "R2",
        "w": "R4",
    }
    assert payload["meta"]["stability_sha256"] == "abc"
    assert payload["meta"]["redundancy_applied"] is False
    # train.py usa la lista tal cual; las columnas sin evidencia no entran
    assert resolve_model_features(["a", "b", "w", "depth_agg"], payload) == ["a", "w"]
    with pytest.raises(ValueError, match="no existen"):
        resolve_model_features(["b"], payload)


# --------------------------------------------------------------------------- R7
def test_r7_thresholds_and_overrides_come_from_config():
    row = _row("campaign_days", calendar_rho=0.85, psi_value_mean=0.3)
    assert _decide([row])["campaign_days"].rule == "R1"
    relaxed = SEL.model_copy(update={"calendar_rho": 0.9})
    assert _decide([row], sel=relaxed)["campaign_days"].rule != "R1"
    tolerant = STAB.model_copy(update={"psi_drop": 0.5})
    assert _decide([row], sel=relaxed, stab_cfg=tolerant)["campaign_days"].action == "keep"
    forced = SEL.model_copy(
        update={"overrides": {"campaign_days": FeatureOverride(action="keep", reason="validado")}}
    )
    d = _decide([row], sel=forced)["campaign_days"]
    assert (d.action, d.rule, d.reason) == ("keep", "override", "validado")
    cfg = load_config("configs/base.yaml")
    assert cfg.features.selection.redundancy_corr == 0.9
    assert cfg.split.calibration_weeks == (69, 76)


# --------------------------------------------------------------------------- D4
def test_calibration_window_is_inside_development():
    cfg = load_config("configs/base.yaml")
    weeks = pd.Series(np.arange(77))
    mask = calibration_mask(weeks, cfg)
    assert weeks[mask].tolist() == list(range(69, 77))
    bad = cfg.model_copy(
        update={"split": cfg.split.model_copy(update={"calibration_weeks": (70, 80)})}
    )
    with pytest.raises(ValueError, match="OOT"):
        calibration_mask(weeks, bad)


def test_r1_applies_to_aggregated_relative_dates():
    # un agregado de fechas relativas (credit_bureau_a_1_x_days_mean) es tan reloj como x_days
    assert is_relative_time("applprev_1_approvaldate_319D_days_sum")
    assert is_relative_time("credit_bureau_a_2_active_pmts_year_1139T_months_min_max")
    assert not is_relative_time("days30_165L")  # recuento de consultas, no una fecha
    row = _row("applprev_1_campaign_days_sum", calendar_rho=0.95, psi_value_mean=0.4)
    assert _decide([row])["applprev_1_campaign_days_sum"].rule == "R1"


def test_r5_tie_break_does_not_depend_on_report_order():
    """Duplicados exactos (mismo Gini, |ρ| = 1): gana siempre el mismo, sea cual sea el orden."""
    z = np.random.default_rng(1).normal(size=3000)
    dev = pl.DataFrame({"x_sum": z, "x_min": z, "x_max": z})
    rows = [_row(f, gini_mean=0.18030418060454903) for f in ("x_sum", "x_min", "x_max")]
    winners = set()
    for order in (rows, rows[::-1], [rows[1], rows[0], rows[2]]):
        stab = pl.DataFrame(order, infer_schema_length=None)
        winners.add(
            tuple(select_stable_features(stab, dev, "gbdt", SEL, STAB, SPLIT, LAST_DEV).features)
        )
    assert winners == {("x_max",)}


# --------------------------------------------------------------------------- R0: protegidos
def test_sex_is_never_a_feature():
    """El sexo (y el género) no es input del modelo en ninguna agregación (ADR-009)."""
    cfg = load_config("configs/base.yaml")
    protected = cfg.features.selection.protected_attributes
    assert {"sex_738L", "gender_992L"} <= set(protected)
    # 1. los artefactos versionados no lo contienen
    for model_type in ("scorecard", "gbdt"):
        flist = load_feature_list(feature_list_path(cfg.paths.artifacts, "strict", model_type))
        assert not [f for f in flist["features"] if is_protected(f, protected)]
    # 2. la selección lo descarta por R0 aunque tenga señal y sea estable
    sel = SEL.model_copy(update={"protected_attributes": protected})
    rows = [_row("person_1_sex_738L_nunique", gini_mean=0.4), _row("sexless_feature")]
    stab = pl.DataFrame(rows, infer_schema_length=None)
    out = {d.feature: d for d in stability_decisions(stab, "gbdt", sel, STAB, 62, LAST_DEV)}
    assert (out["person_1_sex_738L_nunique"].action, out["person_1_sex_738L_nunique"].rule) == (
        "drop",
        "R0",
    )
    assert out["sexless_feature"].action == "keep"
    # 3. el guard de entrenamiento falla si llega
    df = pd.DataFrame({"case_id": [1], "target": [0], "person_1_sex_738L_nunique": [1.0]})
    with pytest.raises(ForbiddenFeatureError, match="protegidos"):
        select_model_features(df, cfg.data, cfg.leakage, protected)
