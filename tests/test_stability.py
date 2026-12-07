import numpy as np
import pandas as pd

from credit_risk.evaluation.stability import csi_table, psi
from credit_risk.monitoring.drift_report import status, weekly_drift_report


def test_psi_identical_is_near_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50_000)
    b = rng.normal(size=50_000)
    assert psi(a, b) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50_000)
    assert 0.10 < psi(a, a + 0.5) < psi(a, a + 1.0)


def test_psi_ignores_nans():
    a = np.array([1, 2, 3, np.nan, 4, 5] * 1000, dtype=float)
    assert np.isfinite(psi(a, a))


def test_csi_ranks_shifted_feature_first():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(size=5000)})
    cur = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(1, 1, 5000)})
    assert csi_table(ref, cur, ["a", "b"]).iloc[0]["feature"] == "b"


def test_status_thresholds():
    assert status(0.05, 0.1, 0.25) == "OK"
    assert status(0.15, 0.1, 0.25) == "WARNING"
    assert status(0.30, 0.1, 0.25) == "ALERT"


def test_drift_report_flags_late_shift(synthetic_credit):
    df = synthetic_credit.copy()
    df["score"] = df["x1"].fillna(0)
    df.loc[df["WEEK_NUM"] >= 50, "x2"] += 1.5
    rep = weekly_drift_report(df, reference_weeks=list(range(20)), features=["x2"])
    late = rep[rep["WEEK_NUM"] >= 50]
    assert (late["worst_feature_psi"] > 0.25).all()
