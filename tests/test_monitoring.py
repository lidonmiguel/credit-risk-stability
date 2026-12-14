"""Informe semanal (monitoring.weekly) y challenger de recalibración en ventana móvil."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.models.calibration import Calibrator, rolling_recalibration
from credit_risk.monitoring.weekly import (
    Thresholds,
    combine,
    drift_tables,
    gap_change,
    oe_status,
    oe_test,
    performance_tables,
    worst,
)

T = Thresholds()


def _scored(n_per_week: int = 4_000, weeks=range(10, 30), seed: int = 0) -> pd.DataFrame:
    """Score bien ordenado; desde la semana 25, la variable x1 deriva y el impago real cae
    a la mitad en los hombres (la PD no se entera: O/E < 1 y brecha por sexo creciente)."""
    rng = np.random.default_rng(seed)
    parts = []
    for w in weeks:
        x1 = rng.normal(1.0 if w >= 25 else 0.0, 1, n_per_week)
        x2 = rng.normal(size=n_per_week)
        sex = rng.choice(["F", "M"], n_per_week)
        age = rng.choice(["<25", "25-34", "35+"], n_per_week, p=[0.2, 0.3, 0.5])
        logit = -3.2 + 0.8 * x2
        p = 1 / (1 + np.exp(-logit))
        true_p = np.where((w >= 25) & (sex == "M"), p * 0.5, p)
        parts.append(
            pd.DataFrame(
                {
                    "WEEK_NUM": w,
                    "target": rng.binomial(1, true_p),
                    "score": p,
                    "pd": p,
                    "x1": x1,
                    "x2": x2,
                    "sex": sex,
                    "age_band": age,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_oe_needs_effect_and_significance():
    # 10 % de desviación con 1.000 impagos esperados: significativa → WARNING
    assert oe_status(0.88, -3.9, 1000, T) == "WARNING"
    # 30 % de desviación pero sin significación (pocos impagos) → OK
    assert oe_status(1.3, 1.2, 12, T) == "OK"
    assert oe_status(0.7, -4.0, 300, T) == "ALERT"
    assert oe_status(1.5, 3.0, 5, T) == "n/a"  # demasiado pequeño para evaluar
    o, e, oe, z = oe_test(np.array([1, 0, 0, 0]), np.array([0.25] * 4))
    assert (o, e, oe) == (1.0, 1.0, 1.0) and z == 0


def test_gap_change_is_directional():
    ref = np.log(1.6)  # la brecha de referencia: hombres con O/E 1,6× el de mujeres
    r, z_up = gap_change(200, 100, 100, 100, ref)  # 2,0×: la brecha crece
    _, z_down = gap_change(120, 100, 100, 100, ref)  # 1,2×: la brecha se cierra
    assert np.isclose(np.exp(r), 2.0) and z_up > 0 > z_down
    assert worst(["OK", "n/a", "WARNING"]) == "WARNING" and worst(["n/a"]) == "n/a"


def test_weekly_report_flags_drift_calibration_and_sex_gap():
    df = _scored()
    ref = list(range(10, 18))
    drift, csi = drift_tables(df, ["x1", "x2"], ref, "WEEK_NUM", "score", T)
    perf, groups = performance_tables(df, ref, "WEEK_NUM", "target", "score", "pd", T)
    weekly = combine(drift, perf).set_index("week")

    assert set(weekly.index) == set(range(18, 30))  # la referencia no se evalúa
    before, after = weekly.loc[18:24], weekly.loc[25:29]
    # drift de x1 desde la semana 25; el score no cambia (x1 no entra en él)
    assert (after["csi_max_feature"] == "x1").all() and (after["csi_status"] == "ALERT").all()
    assert (before["csi_status"] == "OK").all() and (weekly["score_psi_status"] == "OK").all()
    # el impago de los hombres cae a la mitad: O/E de hombres < 1 y la brecha cambia
    assert (after["sex_oe_status"] != "OK").all() and (after["sex_gap_status"] != "OK").all()
    assert (before["sex_gap_status"] == "OK").mean() >= 0.8
    assert (weekly["status"].loc[25:] != "OK").all()
    assert {"week", "group_col", "group", "oe", "z", "status"} <= set(groups.columns)
    assert set(groups["group_col"]) == {"sex", "age_band"}


def test_rolling_recalibration_uses_only_past_labelled_weeks():
    rng = np.random.default_rng(1)
    weeks = np.repeat(np.arange(60, 80), 3_000)
    raw = rng.beta(1, 20, len(weeks))
    # el impago real cae con el tiempo: el calibrador fijo se queda alto
    drift = np.interp(weeks, [60, 79], [1.0, 0.5])
    y = rng.binomial(1, np.clip(raw * drift, 0, 1))
    target = list(range(70, 80))

    pd_roll, fits = rolling_recalibration(raw, y, weeks, target, window=8, label_lag=0)
    assert np.isnan(pd_roll[weeks < 70]).all() and not np.isnan(pd_roll[weeks >= 70]).any()
    assert fits[0]["fit_weeks"] == "62-69" and fits[-1]["fit_weeks"] == "71-78"
    _, fits_lag = rolling_recalibration(raw, y, weeks, target, window=8, label_lag=4)
    assert fits_lag[0]["fit_weeks"] == "58-65"  # ventana truncada: solo hay datos desde la 60

    # sin fuga: cambiar las etiquetas de la semana evaluada no cambia su PD
    y2 = y.copy()
    y2[weeks == 75] = 1 - y2[weeks == 75]
    pd_roll2, _ = rolling_recalibration(raw, y2, weeks, [75], window=8, label_lag=0)
    assert np.allclose(pd_roll[weeks == 75], pd_roll2[weeks == 75])

    fixed = Calibrator("sigmoid").fit(raw[weeks < 70], y[weeks < 70]).transform(raw)
    late = weeks >= 76
    oe_fixed = y[late].sum() / fixed[late].sum()
    oe_roll = y[late].sum() / pd_roll[late].sum()
    assert abs(oe_roll - 1) < abs(oe_fixed - 1)  # la ventana móvil sigue al prior


def test_rolling_recalibration_fails_without_labels():
    weeks = np.repeat([1, 2], 10)
    with pytest.raises(ValueError, match="sin datos"):
        rolling_recalibration(np.full(20, 0.1), np.zeros(20), weeks, [2], window=1)


def test_known_group_level_is_not_an_alarm_but_a_change_is():
    """Un grupo con O/E estable de 0,7 desde la referencia no alarma cada semana (fatiga);
    si se descalibra más que la cartera, sí."""
    from credit_risk.monitoring.weekly import group_calibration

    rng = np.random.default_rng(3)
    parts = []
    for w in range(10, 30):
        n = 20_000
        sex = rng.choice(["F", "M"], n)
        p = rng.beta(2, 60, n)
        factor = np.where(sex == "F", 0.7, 1.3)  # nivel conocido desde la referencia
        if w >= 25:
            factor = np.where(sex == "F", 0.35, factor)  # y luego un cambio real en F
        y = rng.binomial(1, np.clip(p * factor, 0, 1))
        parts.append(pd.DataFrame({"WEEK_NUM": w, "target": y, "pd": p, "sex": sex}))
    df = pd.concat(parts, ignore_index=True)
    g = group_calibration(df, ["sex"], "WEEK_NUM", "target", "pd", T, list(range(10, 18)))
    f = g[g["group"] == "F"].set_index("week")
    assert f.loc[18:24, "oe"].mean() == pytest.approx(0.7, abs=0.05)  # el nivel se reporta
    assert (f.loc[18:24, "status"] == "OK").mean() >= 0.8  # pero no alarma
    assert (f.loc[25:, "status"] != "OK").all()  # el cambio sí
