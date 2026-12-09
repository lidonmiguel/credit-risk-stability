"""Estabilidad temporal de variables (notebook 02): Gini y PSI semanales, sensibilidad al
desfase de extracción, cambio de población frente a cambio de relación y validación
adversarial.

Convenciones:
- Las entradas son ``polars.DataFrame`` a nivel caso con la columna de semana y el target.
- El Gini univariante de una variable es ``2·AUC − 1`` usando su valor como score, sobre los
  casos con valor (los nulos se miden aparte con la cobertura). Se calcula *con signo*; para
  comparar variables se orienta con el signo de su Gini en el periodo de referencia.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata

from credit_risk.evaluation.metrics import wilson_interval

EPS = 1e-6


# --------------------------------------------------------------------------- Gini semanal
def weekly_univariate_gini(
    df: pl.DataFrame,
    features: Sequence[str],
    week_col: str = "WEEK_NUM",
    target_col: str = "target",
    min_defaults: int = 10,
    chunk: int = 15,
) -> pl.DataFrame:
    """Gini univariante (con signo) de cada variable en cada semana.

    AUC por la fórmula de Mann-Whitney con rangos medios (empates correctos). Semanas con
    menos de ``min_defaults`` impagos o no impagos con valor → Gini nulo.
    Devuelve ``feature, week, n, n_defaults, coverage, gini``.
    """
    totals = df.group_by(week_col).agg(pl.len().alias("_n_week"))
    parts = []
    for i in range(0, len(features), chunk):
        cols = list(features[i : i + chunk])
        long = (
            df.select(week_col, target_col, *(pl.col(c).cast(pl.Float64) for c in cols))
            .unpivot(index=[week_col, target_col], variable_name="feature", value_name="value")
            .drop_nulls("value")
            .filter(pl.col("value").is_not_nan())
            .with_columns(pl.col("value").rank("average").over("feature", week_col).alias("r"))
        )
        parts.append(
            long.group_by("feature", week_col).agg(
                pl.len().alias("n"),
                pl.col(target_col).sum().alias("n_defaults"),
                (pl.col("r") * pl.col(target_col)).sum().alias("_r1"),
            )
        )
    out = pl.concat(parts).join(totals, on=week_col)
    n1, n0 = pl.col("n_defaults"), pl.col("n") - pl.col("n_defaults")
    auc = (pl.col("_r1") - n1 * (n1 + 1) / 2) / (n1 * n0)
    ok = (n1 >= min_defaults) & (n0 >= min_defaults)
    return (
        out.with_columns(
            (pl.col("n") / pl.col("_n_week")).alias("coverage"),
            pl.when(ok).then(2 * auc - 1).otherwise(None).alias("gini"),
        )
        .select("feature", pl.col(week_col).alias("week"), "n", "n_defaults", "coverage", "gini")
        .sort("feature", "week")
    )


def orient_gini(weekly: pl.DataFrame, reference_weeks: Sequence[int]) -> pl.DataFrame:
    """Añade ``sign`` (signo del Gini medio en la referencia) y ``gini_oriented``."""
    sign = (
        weekly.filter(pl.col("week").is_in(list(reference_weeks)))
        .group_by("feature")
        .agg(pl.col("gini").mean().sign().fill_null(1).alias("sign"))
        .with_columns(pl.when(pl.col("sign") == 0).then(1).otherwise(pl.col("sign")).alias("sign"))
    )
    return weekly.join(sign, on="feature", how="left").with_columns(
        (pl.col("gini") * pl.col("sign").fill_null(1)).alias("gini_oriented")
    )


# --------------------------------------------------------------------------- correlación
def spearman_block_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    block: int = 8,
    alpha: float = 0.05,
    seed: int = 42,
    min_n: int = 20,
) -> tuple[float, float, float]:
    """Spearman entre dos series semanales con IC por *moving block bootstrap*.

    Las semanas consecutivas están autocorrelacionadas: remuestrear semanas sueltas daría
    intervalos demasiado estrechos. Se remuestrean bloques de ``block`` semanas (pares x, y).
    Devuelve (rho, lo, hi). Ignora pares con nulos; con menos de ``min_n`` pares, o una
    serie constante, devuelve NaN (no hay evidencia, ni a favor ni en contra).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    n = len(x)
    if n < max(min_n, 4) or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan"), float("nan")

    def rho(a: np.ndarray, b: np.ndarray) -> float:
        ra, rb = rankdata(a), rankdata(b)
        if ra.std() == 0 or rb.std() == 0:
            return float("nan")
        return float(np.corrcoef(ra, rb)[0, 1])

    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boots = np.array([rho(x[i], y[i]) for i in idx])
    boots = boots[~np.isnan(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if len(boots) else (np.nan, np.nan)
    return rho(x, y), float(lo), float(hi)


def lag_sensitivity(
    weekly: pl.DataFrame,
    lag: pl.DataFrame,
    value_col: str = "gini_oriented",
    lag_col: str = "lag",
    weeks: Sequence[int] | None = None,
    **bootstrap_kw,
) -> pl.DataFrame:
    """Spearman (y su IC) entre el desfase de extracción semanal y ``value_col`` por variable.

    ``lag``: columnas ``week`` y ``lag_col``. Sospechosa de fuga si el IC queda entero por
    encima de 0: cuanto más "futuro" visible, mejor discrimina la variable.
    """
    data = weekly.join(lag.select("week", lag_col), on="week", how="inner")
    if weeks is not None:
        data = data.filter(pl.col("week").is_in(list(weeks)))
    rows = []
    for (feat,), g in data.sort("week").group_by("feature", maintain_order=True):
        r, lo, hi = spearman_block_bootstrap(
            g[lag_col].to_numpy(), g[value_col].to_numpy(), **bootstrap_kw
        )
        rows.append({"feature": feat, "lag_corr": r, "lag_corr_lo": lo, "lag_corr_hi": hi})
    # NaN (sin evidencia) nunca es sospecha: en Polars NaN > 0 es True
    return (
        pl.DataFrame(rows)
        .with_columns(pl.col("lag_corr", "lag_corr_lo", "lag_corr_hi").fill_nan(None))
        .with_columns((pl.col("lag_corr_lo") > 0).fill_null(False).alias("lag_suspect"))
    )


def combine_lag_tests(tests: Mapping[str, pl.DataFrame], primary: str = "strict") -> pl.DataFrame:
    """Une varias pruebas de ``lag_sensitivity`` (p. ej. strict, competition, delta).

    ``lag_corr`` y su IC salen de ``primary``; ``lag_suspect`` es True si **cualquiera** de
    las pruebas lo marca, y ``lag_tests`` dice cuáles.
    """
    out = tests[primary].select("feature", "lag_corr", "lag_corr_lo", "lag_corr_hi")
    names = []
    for name, t in tests.items():
        out = out.join(
            t.select("feature", pl.col("lag_suspect").alias(f"_s_{name}")), on="feature", how="left"
        )
        names.append(name)
    flags = [pl.col(f"_s_{n}").fill_null(False) for n in names]
    which = (
        pl.concat_list([pl.when(pl.col(f"_s_{n}").fill_null(False)).then(pl.lit(n)) for n in names])
        .list.drop_nulls()
        .list.join(",")
    )
    return out.with_columns(
        pl.any_horizontal(flags).alias("lag_suspect"), which.alias("lag_tests")
    ).drop([f"_s_{n}" for n in names])


# --------------------------------------------------------------------------- PSI
def _psi(ref_pct: np.ndarray, cur_pct: np.ndarray) -> float:
    ref_pct, cur_pct = np.clip(ref_pct, EPS, None), np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _bin_numeric(values: np.ndarray, ref_values: np.ndarray, n_bins: int) -> tuple[np.ndarray, int]:
    """Índice de tramo por deciles de la referencia; los nulos van a un tramo propio."""
    ref = ref_values[~np.isnan(ref_values)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1])) if len(ref) else []
    idx = np.searchsorted(edges, values, side="right")
    n_cat = len(edges) + 2
    idx[np.isnan(values)] = n_cat - 1
    return idx, n_cat


def _bin_categorical(values: np.ndarray, ref_values: np.ndarray) -> tuple[np.ndarray, int]:
    cats = {c: i for i, c in enumerate(pd.unique(ref_values[pd.notna(ref_values)]))}
    other, missing = len(cats), len(cats) + 1
    idx = np.array([missing if pd.isna(v) else cats.get(v, other) for v in values], dtype=np.int64)
    return idx, len(cats) + 2


def weekly_psi(
    df: pl.DataFrame,
    features: Sequence[str],
    reference_weeks: Sequence[int],
    week_col: str = "WEEK_NUM",
    n_bins: int = 10,
) -> pl.DataFrame:
    """PSI de cada variable en cada semana frente a la ventana de referencia.

    Numéricas: deciles de la referencia; categóricas (texto/booleano): categorías de la
    referencia + "otra". Devuelve ``feature, week, psi, psi_value, coverage``:

    - ``psi``: con el nulo como tramo propio (un cambio de cobertura también es drift).
    - ``psi_value``: solo entre valores informados. Separa "la fuente se enciende/apaga"
      (cobertura) de "los valores cambian" (deriva de valor).
    - ``coverage``: % de casos con valor en la semana.
    """
    weeks = df[week_col].to_numpy()
    uniq = np.unique(weeks)
    pos = np.searchsorted(uniq, weeks)
    ref_mask = np.isin(weeks, np.asarray(reference_weeks))
    rows = []
    for f in features:
        s = df[f]
        if s.dtype.is_numeric():
            v = s.cast(pl.Float64).fill_nan(None).to_numpy()
            v = np.where(pd.isna(v), np.nan, v).astype(float)
            idx, n_cat = _bin_numeric(v, v[ref_mask], n_bins)
        else:
            v = s.cast(pl.String).to_numpy()
            idx, n_cat = _bin_categorical(v, v[ref_mask])
        # el último tramo es siempre el nulo (ver _bin_numeric / _bin_categorical)
        counts = np.bincount(pos * n_cat + idx, minlength=len(uniq) * n_cat)
        counts = counts.reshape(len(uniq), n_cat).astype(float)
        ref_counts = np.bincount(idx[ref_mask], minlength=n_cat).astype(float)
        ref_pct = ref_counts / max(ref_counts.sum(), 1)
        totals = np.clip(counts.sum(axis=1, keepdims=True), 1, None)
        pct = counts / totals
        ref_val, val = ref_counts[:-1], counts[:, :-1]
        for i, w in enumerate(uniq):
            ok = ref_val.sum() > 0 and val[i].sum() > 0
            rows.append(
                {
                    "feature": f,
                    "week": int(w),
                    "psi": _psi(ref_pct, pct[i]),
                    "psi_value": _psi(ref_val / ref_val.sum(), val[i] / val[i].sum())
                    if ok
                    else float("nan"),
                    "coverage": float(1 - counts[i, -1] / totals[i, 0]),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("psi_value").fill_nan(None))


def period_psi(
    df: pl.DataFrame,
    features: Sequence[str],
    period_col: str,
    reference: str,
    n_bins: int = 10,
) -> pl.DataFrame:
    """PSI de cada variable en cada periodo (etiqueta) frente al periodo ``reference``."""
    codes = {p: i for i, p in enumerate(df[period_col].unique(maintain_order=True).to_list())}
    tmp = df.with_columns(pl.col(period_col).replace_strict(codes).alias("_p"))
    out = weekly_psi(tmp, features, [codes[reference]], week_col="_p", n_bins=n_bins)
    inv = {i: p for p, i in codes.items()}
    return out.with_columns(
        pl.col("week").replace_strict(inv, return_dtype=pl.String).alias(period_col)
    ).drop("week")


# --------------------------------------------------------------------------- resumen
def feature_stability_table(
    gini_weekly: pl.DataFrame,
    psi_weekly: pl.DataFrame,
    lag: pl.DataFrame | None,
    eval_weeks: Sequence[int],
    psi_review: float = 0.10,
    psi_drop: float = 0.25,
    min_gini: float = 0.01,
    max_relative_decay: float = 0.5,
    reference_weeks: Sequence[int] | None = None,
    coverage_tol: float = 0.20,
    last_weeks: int = 10,
) -> pl.DataFrame:
    """Una fila por variable: psi_max, psi_mean, gini_mean, gini_slope, lag_corr y flag.

    Todo sobre ``eval_weeks`` (desarrollo fuera de la referencia; el OOT no se usa para
    seleccionar). ``gini_slope``: pendiente OLS del Gini orientado por semana; ``decay`` =
    caída total a lo largo del periodo / Gini medio.

    Flag recomendado:
    - **drop**: fuga sospechada (``lag_suspect``), deriva sostenida (psi_mean ≥ psi_drop)
      o sin señal (gini_mean < min_gini).
    - **review**: picos de deriva (psi_max ≥ psi_drop), deriva moderada (psi_mean ≥
      psi_review) o pérdida de poder (decay > max_relative_decay).
    - **keep**: el resto.

    Cobertura (si ``psi_weekly`` trae ``psi_value``/``coverage`` y hay ``reference_weeks``):
    se compara la cobertura de la referencia con la de las últimas ``last_weeks`` semanas.
    - **fuente_desaparece** (drop): pasa de ≥ 25 % a < 5 %: no existirá en producción.
    - **cobertura** (review en lugar de drop): el PSI alto se explica por un cambio de
      cobertura ≥ ``coverage_tol`` mientras los valores informados son estables
      (``psi_value_mean`` < psi_drop). La fuente existe hoy, pero el histórico de
      entrenamiento la ve parcialmente: hay que decidir cómo entrenarla.
    """
    ew = list(eval_weeks)
    g = gini_weekly.filter(pl.col("week").is_in(ew)).drop_nulls("gini_oriented")
    slope = (
        g.group_by("feature")
        .agg(
            pl.col("gini_oriented").mean().alias("gini_mean"),
            pl.cov("week", "gini_oriented").alias("_cov"),
            pl.col("week").var().alias("_var"),
            pl.col("coverage").mean().alias("coverage_mean"),
            pl.len().alias("n_weeks"),
        )
        .with_columns((pl.col("_cov") / pl.col("_var")).alias("gini_slope"))
        .drop("_cov", "_var")
    )
    psi = (
        psi_weekly.filter(pl.col("week").is_in(ew))
        .group_by("feature")
        .agg(pl.col("psi").max().alias("psi_max"), pl.col("psi").mean().alias("psi_mean"))
    )
    has_cov = {"psi_value", "coverage"} <= set(psi_weekly.columns) and reference_weeks
    if has_cov:
        last = sorted(ew)[-last_weeks:]
        cov = psi_weekly.group_by("feature").agg(
            pl.col("psi_value").filter(pl.col("week").is_in(ew)).mean().alias("psi_value_mean"),
            pl.col("coverage")
            .filter(pl.col("week").is_in(list(reference_weeks)))
            .mean()
            .alias("coverage_ref"),
            pl.col("coverage").filter(pl.col("week").is_in(last)).mean().alias("coverage_last"),
        )
        psi = psi.join(cov, on="feature", how="left")
    else:
        psi = psi.with_columns(
            pl.lit(None, pl.Float64).alias(c)
            for c in ("psi_value_mean", "coverage_ref", "coverage_last")
        )
    out = psi.join(slope, on="feature", how="full", coalesce=True)
    if lag is not None:
        out = out.join(lag, on="feature", how="left")
        if "lag_tests" in out.columns:  # combine_lag_tests: qué prueba levantó la sospecha
            out = out.with_columns(pl.col("lag_tests").fill_null(""))
    else:
        out = out.with_columns(
            pl.lit(None, pl.Float64).alias("lag_corr"), pl.lit(False).alias("lag_suspect")
        )
    span = max(ew) - min(ew)
    decay = (-pl.col("gini_slope") * span / pl.col("gini_mean")).alias("decay")
    out = out.with_columns(decay)
    gone = ((pl.col("coverage_ref") >= 0.25) & (pl.col("coverage_last") < 0.05)).fill_null(False)
    cov_break = (
        ((pl.col("coverage_last") - pl.col("coverage_ref")).abs() >= coverage_tol)
        & (pl.col("psi_value_mean").fill_null(0) < psi_drop)
        & ~gone
    ).fill_null(False)
    psi_drift = (pl.col("psi_mean") >= psi_drop).fill_null(False) & ~cov_break
    drop = (
        pl.col("lag_suspect").fill_null(False)
        | psi_drift
        | gone
        | (pl.col("gini_mean").fill_null(0) < min_gini)
    )
    review = (
        (pl.col("psi_max") >= psi_drop)
        | (pl.col("psi_mean") >= psi_review)
        | (pl.col("decay") > max_relative_decay)
        | cov_break
    ).fill_null(False)
    reason = pl.concat_str(
        [
            pl.when(pl.col("lag_suspect").fill_null(False)).then(pl.lit("fuga?")),
            pl.when(gone).then(pl.lit("fuente_desaparece")),
            pl.when(cov_break).then(pl.lit("cobertura")),
            pl.when(psi_drift).then(pl.lit("psi_mean")),
            pl.when(pl.col("gini_mean").fill_null(0) < min_gini).then(pl.lit("sin_señal")),
            pl.when((pl.col("psi_max") >= psi_drop) & ~cov_break).then(pl.lit("psi_max")),
            pl.when((pl.col("psi_mean") >= psi_review) & (pl.col("psi_mean") < psi_drop)).then(
                pl.lit("psi_moderado")
            ),
            pl.when(pl.col("decay") > max_relative_decay).then(pl.lit("pierde_poder")),
        ],
        separator=",",
        ignore_nulls=True,
    )
    return out.with_columns(
        pl.when(drop)
        .then(pl.lit("drop"))
        .when(review)
        .then(pl.lit("review"))
        .otherwise(pl.lit("keep"))
        .alias("flag"),
        reason.alias("reason"),
    ).sort("flag", "gini_mean", descending=[False, True])


# --------------------------------------------------------------------------- calibración
def calibration_by_decile(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray | None = None, n_bins: int = 10
) -> pl.DataFrame:
    """PD media predicha frente a tasa observada (con Wilson) por decil de predicción.

    Con ``groups`` (p. ej. periodo), los deciles se calculan dentro de cada grupo.
    """
    groups = np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yy, pp = np.asarray(y)[m], np.asarray(p)[m]
        dec = pd.qcut(pd.Series(pp).rank(method="first"), n_bins, labels=False).to_numpy()
        for d in range(n_bins):
            k = dec == d
            rows.append(
                {
                    "group": g,
                    "decile": d + 1,
                    "n": int(k.sum()),
                    "defaults": int(yy[k].sum()),
                    "pred_mean": float(pp[k].mean()),
                }
            )
    out = pl.DataFrame(rows)
    lo, hi = wilson_interval(out["defaults"].to_numpy(), out["n"].to_numpy())
    return out.with_columns(
        (pl.col("defaults") / pl.col("n")).alias("observed"),
        pl.Series("ci_low", lo),
        pl.Series("ci_high", hi),
    )


def shift_decomposition(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, reference: str
) -> pl.DataFrame:
    """¿Cambio de población o de relación? Por periodo, frente a ``reference``:

    - ``delta_observed``: cambio de la tasa de impago observada.
    - ``delta_predicted``: cambio de la PD media que predice un modelo entrenado en la
      referencia. Solo puede moverse si cambian las variables → *covariate shift*.
    - ``covariate_share`` = delta_predicted / delta_observed: parte del cambio que explica
      la composición; el resto (``1 − share``) es cambio de relación (*concept/prior shift*).
    - ``oe_ratio``: observado / esperado (calibración global del modelo de referencia).
    """
    df = pl.DataFrame({"g": groups, "y": y, "p": p})
    per = df.group_by("g").agg(
        pl.len().alias("n"),
        pl.col("y").mean().alias("observed"),
        pl.col("p").mean().alias("predicted"),
    )
    ref = per.filter(pl.col("g") == reference).row(0, named=True)
    lo, hi = wilson_interval((per["observed"] * per["n"]).round().to_numpy(), per["n"].to_numpy())
    return (
        per.with_columns(
            pl.Series("obs_ci_low", lo),
            pl.Series("obs_ci_high", hi),
            (pl.col("observed") - ref["observed"]).alias("delta_observed"),
            (pl.col("predicted") - ref["predicted"]).alias("delta_predicted"),
            (pl.col("observed") / pl.col("predicted")).alias("oe_ratio"),
        )
        .with_columns(
            pl.when(pl.col("g") == reference)
            .then(None)
            .otherwise(pl.col("delta_predicted") / pl.col("delta_observed"))
            .alias("covariate_share")
        )
        .rename({"g": "period"})
    )


def reference_logit(seed: int = 42, c: float = 1.0):
    """Logística sencilla y robusta para diagnosticar deriva (no es un modelo candidato).

    Mediana + indicador de nulo (el nulo es información) → transformación por cuantiles a
    normal (colas pesadas de importes sin recortes manuales) → logística L2.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        QuantileTransformer(
            n_quantiles=200, output_distribution="normal", subsample=200_000, random_state=seed
        ),
        LogisticRegression(C=c, max_iter=2000),
    )


# --------------------------------------------------------------------------- adversarial
def adversarial_validation(
    x: pd.DataFrame,
    is_later: np.ndarray,
    params: Mapping | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Clasificador periodo A vs B (LightGBM, CV estratificada). AUC ≈ 0,5 → indistinguibles.

    Devuelve (AUC por fold, importancia media por ganancia normalizada a 1).
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    p = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "importance_type": "gain",
        "verbose": -1,
        "random_state": seed,
    } | dict(params or {})
    y = np.asarray(is_later).astype(int)
    aucs, imps = [], []
    for k, (tr, va) in enumerate(
        StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, y)
    ):
        m = lgb.LGBMClassifier(**p).fit(x.iloc[tr], y[tr])
        aucs.append({"fold": k, "auc": roc_auc_score(y[va], m.predict_proba(x.iloc[va])[:, 1])})
        imp = m.feature_importances_.astype(float)
        imps.append(imp / imp.sum() if imp.sum() else imp)
    importance = pl.DataFrame({"feature": list(x.columns), "importance": np.mean(imps, axis=0)})
    return pl.DataFrame(aucs), importance.sort("importance", descending=True)
