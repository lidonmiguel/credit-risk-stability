import numpy as np

from credit_risk.evaluation.metrics import gini
from credit_risk.features.woe import WoEBinner
from credit_risk.models.calibration import Calibrator, pd_to_score
from credit_risk.models.scorecard import Scorecard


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
