"""Control de entrada fail-loud: proporción de nulos por variable frente a la de desarrollo.

Por qué: el contrato de tipos (``data.load.conform``) ya falla si un valor no es
representable, pero hay caminos silenciosos que no rompen nada y degradan el score: una
columna que no llega (se rellena con nulos), una tabla con otra cobertura, un cambio de
codificación aguas arriba que deja una agregación vacía. Todos se ven igual al final: la
proporción de nulos de alguna variable del modelo se aleja de la de desarrollo.

Perfil (se guarda con el modelo):
- ``ref``: proporción de nulos en las semanas de referencia (las del OOT, las más recientes);
- ``tol``: ``max(tol_min, tol_mult · máx. desviación semanal observada)`` en la ventana de
  variación. Una variable que ya oscila mucho en desarrollo tiene más holgura; una estable,
  la mínima. Así el control no salta por la deriva normal y sí por una rotura.

Además, una variable que llega 100 % nula cuando en referencia no lo era (``ref < full_null_ref``)
es un error con cualquier tolerancia (firma de una columna que no ha llegado), siempre que eso
sea improbable por azar: ``ref ** n < full_null_p``. Con 10 casos y ``ref`` = 0,85, que todos
vengan nulos pasa un 20 % de las veces y no es una rotura; con 500 casos, sí.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class InputDriftError(ValueError):
    """La entrada no se parece a la de desarrollo: no se puntúa en silencio.

    ``violations``: una entrada por variable (feature, ref, obs, tol, rule).
    """

    def __init__(self, msg: str, violations: list[dict] | None = None):
        super().__init__(msg)
        self.violations = violations or []


@dataclass(frozen=True)
class NullCheckCfg:
    tol_min: float = 0.20
    tol_mult: float = 1.5
    full_null_ref: float = 0.90
    full_null_p: float = 1e-6  # prob. por azar de que todos los casos vengan nulos
    min_rows: int = 500  # por debajo, la proporción es ruido: solo se aplica la regla del 100 %


def null_profile(
    df: pd.DataFrame,
    features: list[str],
    weeks: pd.Series | np.ndarray,
    ref_weeks: tuple[int, int],
    var_weeks: tuple[int, int],
    cfg: NullCheckCfg = NullCheckCfg(),
) -> dict[str, dict[str, float]]:
    """Perfil de nulos por variable: ``{feature: {"ref": r, "tol": t}}``."""
    w = pd.Series(np.asarray(weeks), index=df.index)
    isna = df[features].isna()
    ref = isna[w.between(*ref_weeks)].mean()
    weekly = isna[w.between(*var_weeks)].groupby(w[w.between(*var_weeks)]).mean()
    dev = (weekly - ref).abs().max().fillna(0.0)
    tol = np.maximum(cfg.tol_min, cfg.tol_mult * dev)
    return {f: {"ref": round(float(ref[f]), 6), "tol": round(float(tol[f]), 6)} for f in features}


def check_null_rates(
    df: pd.DataFrame, profile: dict[str, dict[str, float]], cfg: NullCheckCfg = NullCheckCfg()
) -> pd.DataFrame:
    """Variables fuera de perfil (vacío si todo va bien): feature, ref, obs, tol, rule."""
    rows = []
    n = len(df)
    for f, p in profile.items():
        obs = float(df[f].isna().mean()) if f in df.columns else 1.0
        if obs >= 1.0 and p["ref"] < cfg.full_null_ref and p["ref"] ** n < cfg.full_null_p:
            rows.append((f, p["ref"], obs, p["tol"], "100% nula"))
        elif n >= cfg.min_rows and abs(obs - p["ref"]) > p["tol"]:
            rows.append((f, p["ref"], obs, p["tol"], "proporción"))
    return pd.DataFrame(rows, columns=["feature", "ref", "obs", "tol", "rule"])


RULES = ("100% nula", "proporción")


def assert_null_rates(
    df: pd.DataFrame,
    profile: dict[str, dict[str, float]],
    cfg: NullCheckCfg = NullCheckCfg(),
    rules: tuple[str, ...] = RULES,
) -> None:
    """``rules`` limita qué reglas hacen fallar (diagnóstico: ¿falta una columna o cambia la
    cobertura?). En producción, siempre las dos."""
    bad = check_null_rates(df, profile, cfg)
    bad = bad[bad["rule"].isin(rules)]
    if len(bad):
        detail = bad.sort_values("obs", ascending=False).head(10).to_string(index=False)
        raise InputDriftError(
            f"{len(bad)} variables con nulos fuera de perfil (n={len(df)}):\n{detail}",
            bad.to_dict("records"),
        )
