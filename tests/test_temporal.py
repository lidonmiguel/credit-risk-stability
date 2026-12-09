import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.data.aggregate import select_aggregates
from credit_risk.monitoring import temporal as tm


@pytest.fixture
def weekly_df():
    rng = np.random.default_rng(0)
    n = 4000
    week = np.repeat(np.arange(4), n // 4)
    y = rng.binomial(1, 0.2, n)
    good = y * 1.0 + rng.normal(0, 1, n)  # informativa
    bad = -good  # misma señal, signo opuesto
    ties = np.round(good)  # con empates
    sparse = np.where(rng.random(n) < 0.5, good, np.nan)
    return pl.DataFrame(
        {"WEEK_NUM": week, "target": y, "good": good, "bad": bad, "ties": ties, "sparse": sparse}
    )


def test_weekly_gini_matches_sklearn_with_ties_and_nulls(weekly_df):
    out = tm.weekly_univariate_gini(weekly_df, ["good", "ties", "sparse"], min_defaults=5)
    for feat in ("good", "ties", "sparse"):
        for w in range(4):
            g = weekly_df.filter(pl.col("WEEK_NUM") == w).drop_nans(feat).drop_nulls(feat)
            expected = 2 * roc_auc_score(g["target"], g[feat]) - 1
            got = out.filter((pl.col("feature") == feat) & (pl.col("week") == w))["gini"][0]
            assert got == pytest.approx(expected, abs=1e-9)
    cov = out.filter(pl.col("feature") == "sparse")["coverage"].mean()
    assert cov == pytest.approx(0.5, abs=0.05)


def test_weekly_gini_null_when_too_few_defaults(weekly_df):
    out = tm.weekly_univariate_gini(weekly_df, ["good"], min_defaults=10_000)
    assert out["gini"].null_count() == out.height


def test_orient_gini_flips_negative_features(weekly_df):
    out = tm.orient_gini(tm.weekly_univariate_gini(weekly_df, ["good", "bad"]), [0, 1])
    g = out.group_by("feature").agg(pl.col("gini_oriented").mean()).sort("feature")
    assert g["gini_oriented"][0] == pytest.approx(g["gini_oriented"][1])
    assert (g["gini_oriented"] > 0).all()


def test_spearman_block_bootstrap():
    x = np.arange(60, dtype=float)
    r, lo, hi = tm.spearman_block_bootstrap(x, 2 * x + 1, n_boot=300)
    assert r == pytest.approx(1.0) and lo > 0.95
    rng = np.random.default_rng(1)
    r, lo, hi = tm.spearman_block_bootstrap(rng.normal(size=80), rng.normal(size=80), n_boot=500)
    assert lo < 0 < hi


def test_lag_sensitivity_flags_feature_that_improves_with_lag():
    weeks = np.arange(40)
    lag = pl.DataFrame({"week": weeks, "lag": (weeks % 10).astype(float)})
    rng = np.random.default_rng(2)
    weekly = pl.concat(
        [
            pl.DataFrame(
                {"feature": "leaky", "week": weeks, "gini_oriented": 0.2 + 0.03 * (weeks % 10)}
            ),
            pl.DataFrame(
                {"feature": "clean", "week": weeks, "gini_oriented": 0.3 + rng.normal(0, 0.02, 40)}
            ),
        ]
    )
    out = tm.lag_sensitivity(weekly, lag, n_boot=300).sort("feature")
    assert out["lag_suspect"].to_list() == [False, True]


def test_weekly_psi_numeric_null_and_categorical():
    rng = np.random.default_rng(3)
    n = 2000
    week = np.repeat([0, 1, 2], n)
    stable = rng.normal(size=3 * n)
    shifted = np.concatenate([rng.normal(size=2 * n), rng.normal(2, 1, n)])
    more_nulls = np.where((week == 2) & (rng.random(3 * n) < 0.6), np.nan, stable)
    cat = np.where(week == 2, "nuevo", np.where(rng.random(3 * n) < 0.5, "a", "b"))
    df = pl.DataFrame(
        {"WEEK_NUM": week, "stable": stable, "shifted": shifted, "nulls": more_nulls, "cat": cat}
    )
    out = tm.weekly_psi(df, ["stable", "shifted", "nulls", "cat"], reference_weeks=[0])
    psi = {(r["feature"], r["week"]): r["psi"] for r in out.iter_rows(named=True)}
    assert psi[("stable", 1)] < 0.02 and psi[("stable", 2)] < 0.02
    assert psi[("shifted", 2)] > 0.25
    assert psi[("nulls", 2)] > 0.25  # el cambio de cobertura también es drift
    assert psi[("cat", 1)] < 0.02 and psi[("cat", 2)] > 1


def test_period_psi_uses_labels():
    df = pl.DataFrame({"period": ["pre"] * 500 + ["post"] * 500, "x": list(range(500)) * 2})
    out = tm.period_psi(df, ["x"], "period", reference="pre")
    assert set(out["period"]) == {"pre", "post"}
    assert out["psi"].max() < 1e-6


def _gini(feature, values, weeks):
    return pl.DataFrame(
        {"feature": feature, "week": weeks, "gini_oriented": values, "coverage": 1.0}
    )


def test_feature_stability_flags():
    weeks = list(range(20, 40))
    w = np.array(weeks, dtype=float)
    gini = pl.concat(
        [
            _gini("ok", np.full(20, 0.3), weeks),
            _gini("decaying", 0.5 - 0.02 * (w - 20), weeks),  # 0.5 → 0.12
            _gini("useless", np.full(20, 0.001), weeks),
            _gini("drifting", np.full(20, 0.3), weeks),
            _gini("leaky", np.full(20, 0.3), weeks),
        ]
    )
    psi = pl.DataFrame(
        {
            "feature": [
                f for f in ("ok", "decaying", "useless", "drifting", "leaky") for _ in weeks
            ],
            "week": weeks * 5,
            "psi": [0.01] * 60 + [0.30] * 20 + [0.01] * 20,
        }
    )
    lag = pl.DataFrame(
        {
            "feature": ["ok", "decaying", "useless", "drifting", "leaky"],
            "lag_corr": [0.0, 0.0, 0.0, 0.0, 0.8],
            "lag_corr_lo": [-0.2, -0.2, -0.2, -0.2, 0.5],
            "lag_corr_hi": [0.2] * 4 + [0.9],
            "lag_suspect": [False, False, False, False, True],
        }
    )
    out = tm.feature_stability_table(gini, psi, lag, weeks)
    flags = dict(zip(out["feature"], out["flag"], strict=True))
    assert flags == {
        "ok": "keep",
        "decaying": "review",
        "useless": "drop",
        "drifting": "drop",
        "leaky": "drop",
    }
    assert out.filter(pl.col("feature") == "leaky")["reason"][0] == "fuga?"
    for col in ("psi_max", "psi_mean", "gini_mean", "gini_slope", "lag_corr", "flag"):
        assert col in out.columns


def test_calibration_and_shift_decomposition():
    rng = np.random.default_rng(4)
    n = 20_000
    period = np.where(np.arange(n) < n // 2, "pre", "post")
    # covariate shift puro: el modelo (p verdadera) explica el descenso
    p = np.where(period == "pre", 0.06, 0.03) * rng.uniform(0.5, 1.5, n)
    y = rng.binomial(1, p)
    cal = tm.calibration_by_decile(y, p, period)
    assert cal["n"].sum() == n and cal.height == 20
    assert cal.filter(pl.col("group") == "pre")["pred_mean"].is_sorted()
    dec = tm.shift_decomposition(y, p, period, reference="pre").sort("period")
    post = dec.filter(pl.col("period") == "post").row(0, named=True)
    assert post["covariate_share"] == pytest.approx(1.0, abs=0.15)
    assert post["oe_ratio"] == pytest.approx(1.0, abs=0.1)
    assert dec.filter(pl.col("period") == "pre")["covariate_share"][0] is None


def test_adversarial_validation_detects_drifting_feature():
    rng = np.random.default_rng(5)
    n = 3000
    later = np.r_[np.zeros(n), np.ones(n)]
    x = pd.DataFrame({"noise": rng.normal(size=2 * n), "drift": rng.normal(size=2 * n) + 2 * later})
    auc, imp = tm.adversarial_validation(x, later, {"n_estimators": 50}, n_splits=3)
    assert auc["auc"].mean() > 0.85
    assert imp["feature"][0] == "drift"
    auc0, _ = tm.adversarial_validation(x[["noise"]], later, {"n_estimators": 50}, n_splits=3)
    assert abs(auc0["auc"].mean() - 0.5) < 0.05


def test_select_aggregates():
    lf = pl.LazyFrame({"case_id": [1, 1, 2], "dpd": [0.0, 30.0, None]})
    out = select_aggregates(lf, "a2", {"dpd": ["max", "count"]}).collect().sort("case_id")
    assert out["a2_dpd_max"].to_list() == [30.0, None]
    assert out["a2_dpd_count"].to_list() == [2, 0]
    assert out["a2_n_records"].to_list() == [2, 1]


def test_combine_lag_tests_any_suspect():
    def t(sus):
        return pl.DataFrame(
            {
                "feature": ["a", "b"],
                "lag_corr": [0.1, 0.2],
                "lag_corr_lo": [-0.1, 0.1],
                "lag_corr_hi": [0.3, 0.4],
                "lag_suspect": sus,
            }
        )

    comp = t([False, True]).filter(pl.col("feature") == "b")  # competition: solo algunas
    out = tm.combine_lag_tests({"strict": t([False, False]), "competition": comp}).sort("feature")
    assert out["lag_suspect"].to_list() == [False, True]
    assert out["lag_tests"].to_list() == ["", "competition"]
    assert out["lag_corr"].to_list() == [0.1, 0.2]


def test_reference_logit_handles_nulls_and_heavy_tails():
    rng = np.random.default_rng(6)
    n = 5000
    risk = rng.normal(size=n)
    amount = np.exp(rng.normal(10, 2, n))  # cola pesada
    y = rng.binomial(1, 1 / (1 + np.exp(-(risk - 2))))
    x = pd.DataFrame({"risk": np.where(rng.random(n) < 0.3, np.nan, risk), "amount": amount})
    m = tm.reference_logit().fit(x, y)
    p = m.predict_proba(x)[:, 1]
    assert roc_auc_score(y, p) > 0.65
    assert p.mean() == pytest.approx(y.mean(), abs=0.01)


def test_lag_sensitivity_no_evidence_is_not_suspect():
    weeks = np.arange(40)
    lag = pl.DataFrame({"week": weeks, "lag": (weeks % 10).astype(float)})
    weekly = pl.concat(
        [
            pl.DataFrame({"feature": "constant", "week": weeks, "gini_oriented": np.zeros(40)}),
            pl.DataFrame(  # solo 8 semanas con Gini: IC degenerado
                {"feature": "short", "week": weeks[:8], "gini_oriented": np.arange(8) * 0.1}
            ),
        ]
    )
    out = tm.lag_sensitivity(weekly, lag, n_boot=200)
    assert out["lag_suspect"].to_list() == [False, False]
    assert out["lag_corr"].null_count() == 2


def test_weekly_psi_separates_coverage_from_value_drift():
    rng = np.random.default_rng(7)
    n = 3000
    week = np.repeat([0, 1], n)
    base_vals = rng.normal(size=2 * n)
    # semana 1: misma distribución de valores, pero la fuente se enciende para todos
    ramp = np.where((week == 0) & (rng.random(2 * n) < 0.7), np.nan, base_vals)
    out = tm.weekly_psi(pl.DataFrame({"WEEK_NUM": week, "ramp": ramp}), ["ramp"], [0])
    w1 = out.filter(pl.col("week") == 1).row(0, named=True)
    assert w1["psi"] > 0.25  # con el nulo como tramo: mucha deriva
    assert w1["psi_value"] < 0.05  # entre valores informados: estable
    assert w1["coverage"] == pytest.approx(1.0)


def test_stability_coverage_rules():
    ref, ev = list(range(0, 10)), list(range(10, 30))
    weeks = ref + ev
    feats = ["ramp_up", "gone", "value_drift"]
    psi_rows = []
    for w in weeks:
        late = w >= 10
        psi_rows += [
            {
                "feature": "ramp_up",
                "week": w,
                "psi": 1.0 if late else 0.0,
                "psi_value": 0.02,
                "coverage": 0.9 if late else 0.3,
            },
            {
                "feature": "gone",
                "week": w,
                "psi": 5.0 if w >= 20 else 0.0,
                "psi_value": None,
                "coverage": 0.0 if w >= 20 else 0.8,
            },
            {
                "feature": "value_drift",
                "week": w,
                "psi": 0.6 if late else 0.0,
                "psi_value": 0.6 if late else 0.0,
                "coverage": 1.0,
            },
        ]
    psi = pl.DataFrame(psi_rows)
    gini = pl.concat([_gini(f, np.full(len(ev), 0.3), ev) for f in feats])
    out = tm.feature_stability_table(gini, psi, None, ev, reference_weeks=ref)
    r = {row["feature"]: row for row in out.iter_rows(named=True)}
    assert (r["ramp_up"]["flag"], r["ramp_up"]["reason"]) == ("review", "cobertura")
    assert r["gone"]["flag"] == "drop" and "fuente_desaparece" in r["gone"]["reason"]
    assert r["value_drift"]["flag"] == "drop" and "psi_mean" in r["value_drift"]["reason"]
    assert r["ramp_up"]["coverage_ref"] == pytest.approx(0.3)
    assert r["ramp_up"]["coverage_last"] == pytest.approx(0.9)
