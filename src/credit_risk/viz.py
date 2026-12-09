"""Gráficos del proyecto con un estilo único (paleta de referencia, tinta neutra).

Reglas: un solo eje Y por panel (dos medidas de distinta escala → dos paneles), una
serie por panel sin leyenda (el título la nombra), rejilla y ejes en segundo plano.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter

SERIES_1 = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
BAND = "#f0f0f0"
MONTHS_ES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.size": 10,
        }
    )


def plot_weekly_base(
    weekly: pl.DataFrame,
    holdout_weeks: int,
    week_col: str = "WEEK_NUM",
    global_rate: float | None = None,
) -> Figure:
    """Casos por semana (barras) y tasa de impago por semana (línea), en dos paneles."""
    apply_style()
    w = weekly.sort(week_col)
    x = w[week_col].to_numpy()
    oot_start = x.max() - holdout_weeks + 0.5

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.35}
    )
    for ax in (ax1, ax2):
        ax.axvspan(oot_start, x.max() + 0.5, color=BAND, zorder=0, lw=0)

    ax1.bar(x, w["n_cases"].to_numpy(), width=0.8, color=SERIES_1, zorder=2)
    ax1.set_title("Solicitudes por semana")
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
    i_min = int(w["n_cases"].arg_min())
    d_min = w["date_min"][i_min]
    n_min = f"{w['n_cases'][i_min]:,}".replace(",", ".")
    ax1.annotate(
        f"mínimo: {n_min} ({MONTHS_ES[d_min.month - 1]} {d_min.year})",
        xy=(x[i_min], w["n_cases"][i_min]),
        # por encima de las barras vecinas para no solaparse con ellas
        xytext=(x[i_min], w["n_cases"].max() * 0.68),
        textcoords="data",
        ha="center",
        color=TEXT_PRIMARY,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": TEXT_SECONDARY, "lw": 0.8},
    )
    ax1.text(
        (oot_start + x.max()) / 2,
        ax1.get_ylim()[1] * 0.92,
        f"OOT ({holdout_weeks} sem.)",
        ha="center",
        color=TEXT_SECONDARY,
        fontsize=9,
    )

    ax2.plot(x, w["default_rate"].to_numpy(), color=SERIES_1, lw=2, zorder=3)
    ax2.set_title("Tasa de impago por semana")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax2.set_ylim(0, w["default_rate"].max() * 1.15)
    if global_rate is not None:
        ax2.axhline(global_rate, color=TEXT_SECONDARY, lw=1, ls=(0, (4, 3)), zorder=2)
        ax2.text(
            x.min(),
            global_rate,
            f" media global {global_rate:.2%}",
            va="bottom",
            color=TEXT_SECONDARY,
            fontsize=9,
        )
    ax2.set_xlabel(week_col)
    ax2.set_xlim(x.min() - 0.5, x.max() + 0.5)
    return fig


def plot_quartile_grid(
    detail: pl.DataFrame,
    columns: list[str],
    reference_rate: float,
    ncols: int = 5,
) -> Figure:
    """Pequeños múltiplos: tasa de impago por cuartil (y tramo nulo) con IC de Wilson al 95 %.

    Mismo eje Y en todos los paneles para comparar magnitudes; la línea discontinua marca
    la tasa media del periodo. El tramo "nulo" va en gris: no es un cuartil.
    """
    apply_style()
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.6 * ncols, 2.5 * nrows), sharey=True, squeeze=False
    )
    order = ["Q1", "Q2", "Q3", "Q4", "nulo"]
    for ax, col in zip(axes.flat, columns, strict=False):
        d = detail.filter(pl.col("column") == col)
        for i, b in enumerate(order):
            row = d.filter(pl.col("bucket") == b)
            if row.is_empty():
                continue
            r, lo, hi = row["default_rate"][0], row["ci_low"][0], row["ci_high"][0]
            color = SERIES_1 if b != "nulo" else TEXT_SECONDARY
            ax.errorbar(
                i,
                r,
                yerr=[[r - lo], [hi - r]],
                fmt="o",
                color=color,
                ms=5,
                elinewidth=1.2,
                capsize=0,
            )
        # Cuartiles vacíos (empates) cortan la línea: no se interpola donde no hay dato
        rates = {b: r for b, r in zip(d["bin"], d["default_rate"], strict=True) if b is not None}
        ax.plot(
            range(4),
            [rates.get(i, float("nan")) for i in range(4)],
            color=SERIES_1,
            lw=1.2,
            zorder=1,
        )
        ax.axhline(reference_rate, color=TEXT_SECONDARY, lw=0.8, ls="--", zorder=0)
        ax.set_xticks(range(len(order)), order)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_title(col, fontsize=9)
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for ax in list(axes.flat)[len(columns) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("tasa de impago")
    fig.suptitle(
        "Tasa de impago por cuartil · IC Wilson 95 % · línea discontinua = media",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout()
    return fig


def plot_lag_scatter(
    data: pl.DataFrame,
    features: list[str],
    stats: pl.DataFrame,
    lag_col: str = "lag",
    value_col: str = "gini_oriented",
    ncols: int = 4,
) -> Figure:
    """Pequeños múltiplos: desfase de extracción semanal (x) frente al Gini semanal (y).

    El título de cada panel lleva la Spearman y su IC por bootstrap de bloques.
    """
    apply_style()
    nrows = -(-len(features) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.5 * nrows), squeeze=False)
    st = {r["feature"]: r for r in stats.iter_rows(named=True)}
    for ax, f in zip(axes.flat, features, strict=False):
        d = data.filter(pl.col("feature") == f)
        ax.scatter(d[lag_col], d[value_col], s=10, color=SERIES_1, alpha=0.7, linewidths=0)
        s = st.get(f)
        sub = (
            f"ρ = {s['lag_corr']:.2f} [{s['lag_corr_lo']:.2f}, {s['lag_corr_hi']:.2f}]" if s else ""
        )
        ax.set_title(f"{f}\n{sub}", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(features) :]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("meses post-decisión visibles")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gini semanal")
    fig.suptitle(
        "Desfase de extracción frente a Gini semanal · Spearman con IC bootstrap 95 %",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout()
    return fig


def plot_observed_vs_predicted(
    weekly: pl.DataFrame,
    bands: dict[str, tuple[float, float]],
    week_col: str = "week",
) -> Figure:
    """Tasa de impago observada y PD media del modelo pre-COVID por semana (mismo eje: tasas).

    ``bands``: periodos sombreados (etiqueta → (semana inicial, final)).
    """
    apply_style()
    w = weekly.sort(week_col)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for label, (a, b) in bands.items():
        ax.axvspan(a - 0.5, b + 0.5, color=BAND, zorder=0)
        ax.text(
            (a + b) / 2,
            1.0,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT_SECONDARY,
        )
    x = w[week_col].to_numpy()
    ax.plot(x, w["observed"].to_numpy(), color=SERIES_1, lw=1.6)
    ax.plot(x, w["predicted"].to_numpy(), color=TEXT_PRIMARY, lw=1.2, ls="--")
    ax.text(x[-1] + 0.8, w["observed"][-1], "observada", color=SERIES_1, va="center", fontsize=9)
    ax.text(
        x[-1] + 0.8,
        w["predicted"][-1],
        "predicha (modelo pre-COVID)",
        color=TEXT_PRIMARY,
        va="center",
        fontsize=9,
    )
    ax.set_xlim(x.min() - 1, x.max() + 14)
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("WEEK_NUM")
    ax.set_title("Tasa de impago observada frente a PD predicha por semana", pad=18)
    fig.tight_layout()
    return fig


def plot_calibration_periods(cal: pl.DataFrame, periods: list[str]) -> Figure:
    """Calibración por deciles en cada periodo: PD predicha (x) frente a observada (y, Wilson)."""
    apply_style()
    fig, axes = plt.subplots(
        1, len(periods), figsize=(3.6 * len(periods), 3.4), sharey=True, sharex=True, squeeze=False
    )
    top = float(max(cal["pred_mean"].max(), cal["ci_high"].max())) * 1.05
    for ax, p in zip(axes[0], periods, strict=True):
        d = cal.filter(pl.col("group") == p).sort("decile")
        ax.plot([0, top], [0, top], color=GRID, lw=1, zorder=0)
        r = d["observed"].to_numpy()
        ax.errorbar(
            d["pred_mean"],
            r,
            yerr=[r - d["ci_low"].to_numpy(), d["ci_high"].to_numpy() - r],
            fmt="o",
            color=SERIES_1,
            ms=4,
            elinewidth=1,
            capsize=0,
        )
        ax.set_title(p, fontsize=10)
        ax.set_xlabel("PD predicha")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=True, color=GRID)
    axes[0, 0].set_ylabel("tasa observada")
    fig.suptitle(
        "Calibración por deciles del modelo pre-COVID · diagonal = calibración perfecta",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout()
    return fig


def plot_importance(importance: pl.DataFrame, top: int = 20, title: str = "") -> Figure:
    """Barras horizontales de importancia (una serie, sin leyenda)."""
    apply_style()
    d = importance.head(top).reverse()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(d) + 1))
    ax.barh(d["feature"].to_list(), d["importance"].to_numpy(), color=SERIES_1, height=0.7)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("importancia (ganancia normalizada)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
