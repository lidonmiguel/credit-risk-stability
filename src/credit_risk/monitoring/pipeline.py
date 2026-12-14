"""Orquestación de ``credit-risk drift`` y ``credit-risk evaluate`` (ADR-010).

Escribe en ``monitoring.out_dir`` (``reports/monitoring/``):

- ``drift_<run>.csv``: PSI del score y resumen del CSI por semana (sin etiqueta).
- ``csi_<run>.csv``: CSI de cada variable top-N por semana.
- ``weekly_<run>.csv``: drift + Gini + O/E global, por sexo y por edad, con el estado global.
- ``groups_<run>.csv``: O/E por semana, sexo y tramo de edad.
- ``recalibration_<run>.csv``: challenger de recalibración en ventana móvil frente al fijo.
- ``summary_<run>.md``: resumen legible.

Las filas de semanas OOT (77–91) se evalúan; la ventana de calibración (69–76) es la
referencia. Solo se escriben agregados, nunca filas por solicitud.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config
from credit_risk.evaluation.fairness import applicant_attributes
from credit_risk.evaluation.metrics import expected_calibration_error
from credit_risk.models.calibration import rolling_recalibration
from credit_risk.monitoring.weekly import (
    Thresholds,
    combine,
    drift_tables,
    oe_status,
    oe_test,
    performance_tables,
)


def thresholds(cfg: Config) -> Thresholds:
    m = cfg.monitoring
    return Thresholds(
        psi_warning=m.psi_warning,
        psi_alert=m.psi_alert,
        gini_drop_warning=m.gini_drop_warning,
        gini_drop_alert=m.gini_drop_alert,
        oe_warning=m.oe_warning,
        oe_alert=m.oe_alert,
        z_warning=m.z_warning,
        z_alert=m.z_alert,
        min_expected=m.min_expected,
    )


def top_features(bundle: dict, x_ref: pd.DataFrame, n: int, seed: int = 42) -> list[str]:
    """Las ``n`` variables más importantes: |SHAP| medio en la referencia (GBDT) o |coef|."""
    model = bundle["model"]
    if hasattr(model, "booster_"):
        from credit_risk.explain.reason_codes import global_importance, shap_contributions

        sample = x_ref.sample(min(len(x_ref), 20_000), random_state=seed)
        contrib, _ = shap_contributions(model, sample)
        return global_importance(contrib, n)["feature"].tolist()
    coefs = model.coefficients()
    return coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index)["feature"][
        :n
    ].tolist()


def load_monitoring_frame(cfg: Config, run_name: str) -> tuple[pd.DataFrame, list[str], list[int]]:
    """Predicciones del run (calibración + OOT) con las variables top-N y los atributos."""
    from credit_risk.models.train import load_run, load_training_frame

    d = cfg.data
    bundle, preds = load_run(cfg, run_name)
    ref_weeks = sorted(preds.loc[preds["sample"] == "calibration", d.week_col].unique().tolist())
    feats_all = load_training_frame(cfg, bundle["features"]).set_index(d.id_col)
    feats_all = feats_all.loc[preds[d.id_col], bundle["features"]]
    ref_ids = preds.loc[preds["sample"] == "calibration", d.id_col]
    feats = top_features(bundle, feats_all.loc[ref_ids], cfg.monitoring.top_features, cfg.seed)
    attrs = applicant_attributes(cfg.paths.raw, "train").set_index(d.id_col)
    df = (
        preds.set_index(d.id_col)
        .join(feats_all[feats])
        .join(attrs[["sex", "age_band"]])
        .reset_index()
    )
    return df, feats, [int(w) for w in ref_weeks]


def recalibration_table(
    df: pd.DataFrame, cfg: Config, oot_weeks: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """O/E y ECE semanales del calibrador fijo (69–76) frente al de ventana móvil."""
    d, m, t = cfg.data, cfg.monitoring, thresholds(cfg)
    y, w = df[d.target_col].to_numpy(), df[d.week_col].to_numpy()
    variants = {"fijo": df["pd"].to_numpy()}
    fits = []
    for lag in m.label_lag_weeks:
        pd_roll, f = rolling_recalibration(
            df["score"].to_numpy(), y, w, oot_weeks, m.recalibration_window, lag
        )
        variants[f"movil_lag{lag}"] = pd_roll
        fits += [{**x, "variant": f"movil_lag{lag}"} for x in f]
    rows = []
    for week in [*oot_weeks, "OOT"]:
        mask = np.isin(w, oot_weeks) if week == "OOT" else w == week
        row = {"week": week, "n": int(mask.sum()), "default_rate": float(y[mask].mean())}
        for name, p in variants.items():
            o, e, oe, z = oe_test(y[mask], p[mask])
            row[f"oe_{name}"] = oe
            row[f"ece_{name}"] = expected_calibration_error(y[mask], p[mask])
            row[f"status_{name}"] = oe_status(oe, z, e, t)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(fits)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_markdown(run: str, weekly: pd.DataFrame, recal: pd.DataFrame, ref_weeks) -> str:
    counts = weekly["status"].value_counts().reindex(["OK", "WARNING", "ALERT"], fill_value=0)
    cols = [
        "week", "status", "score_psi", "csi_max", "gini", "oe", "oe_M", "oe_F", "sex_gap",
        "age_worst_band", "age_worst_oe", "age_worst_oe_rel",
    ]  # fmt: skip
    status_cols = [c for c in weekly.columns if c.endswith("_status")]
    flags = weekly.melt("week", status_cols, "señal", "estado")
    flags = flags[flags["estado"].isin(["WARNING", "ALERT"])]
    by_signal = flags.groupby(["señal", "estado"]).size().unstack(fill_value=0)
    overall = recal[recal["week"] == "OOT"].drop(columns=["week"])
    return "\n\n".join(
        [
            f"# Monitorización semanal · `{run}`",
            f"Referencia: semanas {min(ref_weeks)}–{max(ref_weeks)} (ventana de calibración). "
            f"Semanas evaluadas: {len(weekly)}. Estado global: {counts['OK']} OK, "
            f"{counts['WARNING']} WARNING, {counts['ALERT']} ALERT.",
            "## Semanas",
            _md_table(weekly[[c for c in cols if c in weekly]]),
            "## Señales en WARNING/ALERT (nº de semanas)",
            _md_table(by_signal.reset_index()) if len(by_signal) else "Ninguna.",
            "## Recalibración: fijo frente a ventana móvil (OOT completo)",
            _md_table(overall),
        ]
    )


def run_drift(cfg: Config, run_name: str) -> list[Path]:
    df, feats, ref_weeks = load_monitoring_frame(cfg, run_name)
    drift, csi = drift_tables(
        df, feats, ref_weeks, cfg.data.week_col, "score", thresholds(cfg), cfg.monitoring.psi_bins
    )
    out = Path(cfg.monitoring.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"drift_{run_name}.csv", out / f"csi_{run_name}.csv"]
    drift.to_csv(paths[0], index=False)
    csi.to_csv(paths[1], index=False)
    return paths


def run_evaluate(cfg: Config, run_name: str) -> list[Path]:
    d, t = cfg.data, thresholds(cfg)
    df, feats, ref_weeks = load_monitoring_frame(cfg, run_name)
    drift, csi = drift_tables(df, feats, ref_weeks, d.week_col, "score", t, cfg.monitoring.psi_bins)
    perf, groups = performance_tables(df, ref_weeks, d.week_col, d.target_col, "score", "pd", t)
    weekly = combine(drift, perf)
    oot_weeks = sorted(set(df[d.week_col]) - set(ref_weeks))
    recal, fits = recalibration_table(df, cfg, [int(w) for w in oot_weeks])
    out = Path(cfg.monitoring.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        f"drift_{run_name}.csv": drift,
        f"csi_{run_name}.csv": csi,
        f"weekly_{run_name}.csv": weekly,
        f"groups_{run_name}.csv": groups,
        f"recalibration_{run_name}.csv": recal,
        f"recalibration_fits_{run_name}.csv": fits,
    }
    paths = []
    for name, table in files.items():
        table.to_csv(out / name, index=False)
        paths.append(out / name)
    md = out / f"summary_{run_name}.md"
    md.write_text(summary_markdown(run_name, weekly, recal, ref_weeks) + "\n", encoding="utf-8")
    return [*paths, md]
