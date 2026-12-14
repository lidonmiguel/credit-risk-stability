"""Reproducción mínima: restricciones de monotonía de LightGBM violadas con valores ausentes.

Dos variables gaussianas; la restricción es +1 en ``x0`` y ``x1`` va sin restricción. Se ponen
NaN en un 30 % de ``x1`` (``x0`` no tiene ninguno). Para 400 filas se recorre ``x0`` por 30
cuantiles y se mide si el margen (``raw_score``) baja en algún paso (tolerancia 1e-9).

Uso: ``python scripts/repro_lgbm_monotone.py``. Solo necesita numpy, pandas y lightgbm.
Resultado con LightGBM 4.7.0 (10 semillas):

- sin NaN, ningún método viola la restricción;
- con NaN en ``x1``:
  - ``advanced`` la viola en filas con y sin NaN;
  - ``intermediate``, solo en las filas con ``x1`` NaN;
  - ``basic``, en ninguna.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

N, SHARE_NAN, N_TREES, TOL = 20_000, 0.3, 20, 1e-9
PARAMS = {"num_leaves": 63, "min_child_samples": 100, "learning_rate": 0.1, "verbose": -1}


def make_data(seed: int, with_nan: bool) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"x0": rng.normal(size=N), "x1": rng.normal(size=N)})
    y = (rng.random(N) < 1 / (1 + np.exp(-(-2 + data["x0"] + data["x1"])))).astype(int)
    if with_nan:
        data.loc[rng.random(N) < SHARE_NAN, "x1"] = np.nan
    return data, y.to_numpy()


def violations(method: str, seed: int, with_nan: bool) -> tuple[int, int, int, int, float]:
    """Filas con violación (con / sin NaN en x1), totales y peor caída del margen."""
    data, y = make_data(seed, with_nan)
    model = lgb.LGBMClassifier(
        n_estimators=N_TREES,
        monotone_constraints=[1, 0],
        monotone_constraints_method=method,
        **PARAMS,
    ).fit(data, y)
    rows = data.sample(400, random_state=0)
    grid = np.quantile(data["x0"], np.linspace(0, 1, 30))
    curves = np.empty((len(rows), len(grid)))
    for j, v in enumerate(grid):
        curves[:, j] = model.predict(rows.assign(x0=v), raw_score=True)
    steps = np.diff(curves, axis=1)
    bad = (steps < -TOL).any(axis=1)
    nan_rows = rows["x1"].isna().to_numpy()
    return (
        int(bad[nan_rows].sum()),
        int(nan_rows.sum()),
        int(bad[~nan_rows].sum()),
        int((~nan_rows).sum()),
        float(steps.min()),
    )


def main() -> None:
    print(f"lightgbm {lgb.__version__}")
    head = ("NaN en x1", "método", "filas con NaN", "filas sin NaN", "peor paso")
    print(f"{head[0]:10s} {head[1]:13s} {head[2]:>16s} {head[3]:>16s} {head[4]:>10s}")
    for with_nan in (False, True):
        for method in ("advanced", "intermediate", "basic"):
            tot = np.zeros(4, dtype=int)
            worst = 0.0
            for seed in range(10):
                *counts, w = violations(method, seed, with_nan)
                tot += counts
                worst = min(worst, w)
            print(
                f"{'sí' if with_nan else 'no':10s} {method:13s} "
                f"{tot[0]:>7d} / {tot[1]:<6d} {tot[2]:>7d} / {tot[3]:<6d} {worst:>10.2e}"
            )


if __name__ == "__main__":
    main()
