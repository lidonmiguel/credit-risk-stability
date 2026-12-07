"""Gráficos del proyecto con un estilo único (paleta de referencia, tinta neutra).

Reglas: un solo eje Y por panel (dos medidas de distinta escala → dos paneles), una
serie por panel sin leyenda (el título la nombra), rejilla y ejes en segundo plano.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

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
