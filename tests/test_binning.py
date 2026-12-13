"""Tramos comunes a la WoE y al PSI (features.binning)."""

import numpy as np
import pandas as pd

from credit_risk.features.binning import fit_bins
from credit_risk.features.woe import WoEBinner
from credit_risk.monitoring import temporal as tm


def test_point_mass_low_cardinality_and_continuous():
    rng = np.random.default_rng(0)
    counts = np.where(rng.random(10_000) < 0.9, 0.0, rng.exponential(3, 10_000))
    b = fit_bins(counts, 10)
    assert list(b.masses) == [0.0] and b.n_value == 10  # el 0 aparte + 9 cuantiles
    assert b.assign(np.array([0.0]))[0] == 0 and b.assign(np.array([np.nan]))[0] == b.n_value
    low = fit_bins(np.array([1.0, 2.0, 2.0, 3.0]), 10)
    assert list(low.masses) == [1, 2, 3] and low.n_value == 4  # 3 valores + "otro"
    assert list(low.assign(np.array([2.0, 7.0]))) == [1, 3]
    cont = fit_bins(rng.normal(size=5000), 10)
    assert len(cont.masses) == 0 and cont.n_value == 10


def test_order_follows_value_even_with_a_mass_in_the_middle():
    rng = np.random.default_rng(1)
    x = np.where(rng.random(20_000) < 0.3, 0.0, rng.normal(size=20_000))  # masa en el centro
    b = fit_bins(x, 10)
    reps = b.reps[b.order()]
    assert np.all(np.diff(reps[~np.isnan(reps)]) > 0)


def test_woe_and_psi_use_the_same_partition():
    rng = np.random.default_rng(2)
    x = np.where(rng.random(8000) < 0.6, 0.0, rng.exponential(2, 8000))
    x[rng.random(8000) < 0.1] = np.nan
    y = rng.binomial(1, 0.1, 8000)
    w = WoEBinner(max_bins=10).fit(pd.DataFrame({"x": x}), y)
    idx_psi, n_psi = tm._bin_numeric(x, x, 10)
    assert np.array_equal(w.bins_["x"].assign(x), idx_psi) and w.bins_["x"].n_total == n_psi


def test_binary_with_80pct_zeros_gets_two_bins_and_iv():
    """Con deciles, una binaria con 80 % de ceros caía en un único tramo (IV ≈ 0)."""
    rng = np.random.default_rng(3)
    flag = (rng.random(50_000) < 0.2).astype(float)
    y = rng.binomial(1, np.where(flag == 1, 0.15, 0.05))
    w = WoEBinner(max_bins=10, monotonic=True).fit(pd.DataFrame({"flag": flag}), y)
    assert len(w.woe_["flag"]) == 2 and w.direction_["flag"] == 1
    assert w.iv_["flag"] > 0.1
