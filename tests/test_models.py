import numpy as np
import pandas as pd

from credit_risk.evaluation.metrics import gini
from credit_risk.features.woe import WoEBinner
from credit_risk.models.calibration import Calibrator, pd_to_score
from credit_risk.models.scorecard import Scorecard, vif


def test_woe_iv_ranks_signal_above_noise(synthetic_credit):
    df = synthetic_credit
    b = WoEBinner(max_bins=10).fit(df[["x1", "x2", "noise"]], df["target"])
    iv = b.iv_table().set_index("feature")["iv"]
    assert iv["x1"] > iv["noise"] and iv["x2"] > iv["noise"]
    assert iv["noise"] < 0.02


def test_woe_handles_missing(synthetic_credit):
    df = synthetic_credit
    out = WoEBinner().fit_transform(df[["x1"]], df["target"])
    assert out["woe_x1"].notna().all()


def test_scorecard_learns_signal(synthetic_credit):
    df = synthetic_credit
    tr, te = df[df.WEEK_NUM < 45], df[df.WEEK_NUM >= 45]
    sc = Scorecard(min_iv=0.02).fit(tr[["x1", "x2", "noise"]], tr["target"])
    assert "noise" not in sc.features_
    assert gini(te["target"], sc.predict_proba(te[["x1", "x2", "noise"]])) > 0.4


def test_calibrator_is_monotone():
    rng = np.random.default_rng(0)
    raw = rng.uniform(size=5000)
    y = rng.binomial(1, raw * 0.2)
    cal = Calibrator("isotonic").fit(raw, y)
    out = cal.transform(np.sort(raw))
    assert np.all(np.diff(out) >= 0)


def test_pd_to_score_convention():
    # odds 50:1 → 600 puntos; odds 100:1 → 620 puntos
    assert np.isclose(pd_to_score([1 / 51])[0], 600)
    assert np.isclose(pd_to_score([1 / 101])[0], 620)


# --------------------------------------------------------------------------- publicación
def _collinear(n: int = 60_000, seed: int = 0) -> pd.DataFrame:
    """z2 sube el riesgo por sí sola (corr 0,65 con z1) pero lo BAJA con z1 en el modelo:
    efecto marginal 1,0·0,65 − 0,4 > 0 y efecto parcial −0,4. Una logística sobre WoE le da
    coeficiente positivo (signo contraintuitivo). ``z1_copy`` es casi una copia de z1."""
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = 0.65 * z1 + np.sqrt(1 - 0.65**2) * rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3.0 + 1.0 * z1 - 0.4 * z2))))
    return pd.DataFrame(
        {"z1": z1, "z2": z2, "z1_copy": z1 + 0.05 * rng.normal(size=n), "target": y}
    )


PUBLISH = {"monotonic": True, "max_corr": 0.7, "max_vif": 5.0, "enforce_sign": True}


def test_monotonic_woe_on_u_shaped_variable():
    rng = np.random.default_rng(1)
    x = rng.uniform(-2, 2, 40_000)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 0.8 * x**2 + 0.5 * x))))
    x[rng.random(len(x)) < 0.1] = np.nan
    feats = pd.DataFrame({"x": x})
    free = WoEBinner(max_bins=10).fit(feats, y)
    mono = WoEBinner(max_bins=10, monotonic=True).fit(feats, y)
    assert not free.is_monotonic("x")  # en U: los cuantiles dan una WoE no monótona
    assert mono.is_monotonic("x") and mono.direction_["x"] == 1
    assert -1 in mono.woe_["x"]  # el nulo conserva su propio tramo
    assert len(mono.woe_["x"]) < len(free.woe_["x"])


def test_unconstrained_scorecard_shows_the_sign_problem():
    df = _collinear()
    sc = Scorecard(max_features=5).fit(df[["z1", "z2"]], df["target"])
    coefs = sc.coefficients().set_index("feature")["coef"]
    assert coefs["z1"] < 0 and coefs["z2"] > 0  # z2 invertida por colinealidad


def test_publishable_scorecard_has_all_coefficients_with_expected_sign():
    df = _collinear()
    feats = df[["z1", "z2", "z1_copy"]]
    sc = Scorecard(max_features=5, **PUBLISH).fit(feats, df["target"])
    coefs = sc.coefficients()
    # todos negativos (WoE = ln(buenos/malos): más WoE, menos riesgo)
    assert (coefs["coef"] < 0).all() and coefs["feature"].tolist() == ["z1"]
    rep = sc.selection_report().set_index("feature")
    assert rep.loc["z1_copy", "step"] == "corr"  # |ρ| > 0,7 con z1, que tiene más IV
    assert rep.loc["z2", "step"] == "stepwise" and "signo" in rep.loc["z2", "reason"]
    assert all(sc.binner_.is_monotonic(c) for c in sc.features_)
    assert gini(df["target"], sc.predict_proba(feats)) > 0.3


def test_vif_filter_removes_linear_combination():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=30_000), rng.normal(size=30_000)
    c = 0.5 * a + 0.5 * b + 0.15 * rng.normal(size=30_000)  # |ρ| ≈ 0,69 con a y con b
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 0.6 * a + 0.6 * b))))
    feats = pd.DataFrame({"a": a, "b": b, "c": c})
    sc = Scorecard(max_features=5, max_corr=0.7, max_vif=5.0).fit(feats, y)
    rep = sc.selection_report()
    assert "vif" in set(rep["step"])
    assert vif(sc.binner_.transform(feats, sc.features_)).max() < 5
