import numpy as np
import pandas as pd
import pytest

from credit_risk.evaluation.metrics import (
    expected_calibration_error,
    gini,
    gini_stability,
    ks_statistic,
)


def test_gini_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert gini(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert gini(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(-1.0)


def test_ks_between_0_and_1(synthetic_credit):
    df = synthetic_credit
    ks = ks_statistic(df["target"], df["x2"].mul(-1) + df["x1"].fillna(0))
    assert 0 < ks <= 1


def _weekly_frame(ginis_noise: list[float]) -> pd.DataFrame:
    """Construye semanas donde la calidad de la señal se controla con el ruido."""
    rng = np.random.default_rng(1)
    rows = []
    for w, noise in enumerate(ginis_noise):
        y = rng.binomial(1, 0.1, 3000)
        score = y + rng.normal(scale=noise, size=3000)
        rows.append(pd.DataFrame({"WEEK_NUM": w, "target": y, "score": score}))
    return pd.concat(rows, ignore_index=True)


def test_stability_penalises_degradation():
    stable = _weekly_frame([1.0] * 20)
    degrading = _weekly_frame(list(np.linspace(0.6, 2.5, 20)))
    s_stable = gini_stability(stable, return_components=True)
    s_degr = gini_stability(degrading, return_components=True)
    assert s_degr["slope"] < 0
    assert s_stable["stability"] > s_degr["stability"]


def test_stability_matches_formula():
    df = _weekly_frame([1.0, 1.2, 0.9, 1.5, 1.1, 1.3])
    c = gini_stability(df, return_components=True)
    expected = c["mean_gini"] + 88 * min(0, c["slope"]) - 0.5 * c["resid_std"]
    assert c["stability"] == pytest.approx(expected)


def test_ece_zero_when_perfectly_calibrated():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.3, 200_000)
    y = rng.binomial(1, p)
    assert expected_calibration_error(y, p) < 0.005
    assert expected_calibration_error(y, np.clip(p * 2, 0, 1)) > 0.05


def test_calibration_tests_accept_calibrated_and_reject_shifted_pd():
    """HL y O/E por banda: PD bien calibrada no rechaza; PD × 0,8 sí, en todas las bandas."""
    from credit_risk.evaluation.metrics import band_calibration, hosmer_lemeshow

    rng = np.random.default_rng(1)
    p = rng.beta(1.2, 30, 200_000)
    y = rng.binomial(1, p)
    assert hosmer_lemeshow(y, p)["p_value"] > 0.01
    band = pd.qcut(p, 5, labels=False)
    ok = band_calibration(y, p, band)
    assert ok["oe"].between(0.9, 1.1).all() and (ok["p_value"] > 0.001).all()
    low = band_calibration(y, p * 0.8, band)
    assert hosmer_lemeshow(y, p * 0.8)["p_value"] < 1e-6
    assert (low["oe"] > 1.15).all() and (low["z"] > 0).all()
    assert ok["n"].sum() == len(y) and ok["observed"].sum() == y.sum()
