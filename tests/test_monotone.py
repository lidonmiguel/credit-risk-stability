"""Restricciones de monotonía derivadas de la WoE (features/monotone.py, semana 3)."""

import numpy as np
import pandas as pd

from credit_risk.features.build import Decision, FeatureSelection, write_feature_list
from credit_risk.features.monotone import derive_monotone


def _frame(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    week = rng.integers(10, 67, n)
    up, down, u = rng.normal(size=(3, n))
    flips = rng.normal(size=n)  # sube el riesgo antes de la semana 40 y lo baja después
    binary = (rng.random(n) < 0.2).astype(float)  # 80 % de ceros: un tramo por valor
    sign = np.where(week < 40, 1.0, -1.0)
    logit = -2.5 + 0.8 * up - 0.8 * down + 0.6 * u**2 + 0.8 * sign * flips + 0.7 * binary
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    up_na = np.where(rng.random(n) < 0.3, np.nan, up)  # los nulos no cuentan en la tendencia
    return pd.DataFrame(
        {"WEEK_NUM": week, "target": y, "up": up_na, "down": down, "u": u, "flips": flips,
         "binary": binary, "const": np.ones(n)}
    )  # fmt: skip


def test_directions_only_for_clear_and_stable_trends():
    feats = ["up", "down", "u", "flips", "binary", "const"]
    cons, ev = derive_monotone(_frame(), feats, "target", "WEEK_NUM")
    assert cons == {"up": 1, "down": -1, "binary": 1}
    why = {e.feature: e.reason for e in ev}
    assert why["u"] == "tendencia_debil"  # U: la WoE monótona no la describe
    assert why["flips"] in ("tendencia_debil", "cambia_en_el_tiempo")
    assert why["const"] == "sin_tramos"
    e = {x.feature: x for x in ev}
    assert e["flips"].constraint == 0 and len(set(e["flips"].block_signs)) == 2
    assert e["up"].rho > 0.8 and e["down"].rho < -0.8


def test_feature_artifact_stores_vector_aligned_with_features(tmp_path):
    dec = [Decision(f, "static_0", "keep", "R7", "") for f in ("a", "b", "c")]
    sel = FeatureSelection("gbdt", "strict", dec, monotone={"c": -1, "a": 1})
    import json

    p = write_feature_list(sel, tmp_path / "f.json")
    payload = json.loads(p.read_text("utf-8"))
    assert payload["features"] == ["a", "b", "c"]
    assert payload["monotone_constraints"] == [1, 0, -1]
