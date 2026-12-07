import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_credit() -> pd.DataFrame:
    """Dataset sintético con señal real: x1 sube el riesgo, x2 lo baja."""
    rng = np.random.default_rng(0)
    n = 20_000
    weeks = rng.integers(0, 60, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logit = -3.2 + 0.9 * x1 - 0.6 * x2
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    x1_nan = x1.copy()
    x1_nan[rng.random(n) < 0.05] = np.nan
    return pd.DataFrame(
        {"WEEK_NUM": weeks, "x1": x1_nan, "x2": x2, "noise": rng.normal(size=n), "target": y}
    )
