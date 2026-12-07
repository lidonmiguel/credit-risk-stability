"""Validación temporal por semanas con *embargo*.

La métrica oficial se calcula por ``WEEK_NUM``, así que la validación también debe
respetar el orden temporal: entrenar con semanas pasadas y validar con semanas futuras,
dejando un hueco (``gap_weeks``) entre ambos para evitar fuga por solapamiento.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def holdout_split(
    weeks: pd.Series | np.ndarray, holdout_weeks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reserva las últimas ``holdout_weeks`` semanas como test fuera de tiempo."""
    weeks = np.asarray(weeks)
    cutoff = np.max(weeks) - holdout_weeks
    dev_idx = np.where(weeks <= cutoff)[0]
    oot_idx = np.where(weeks > cutoff)[0]
    return dev_idx, oot_idx


def temporal_folds(
    weeks: pd.Series | np.ndarray,
    n_folds: int = 5,
    valid_weeks: int = 10,
    gap_weeks: int = 2,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Genera folds *expanding window*.

    Fold k: train = semanas [min, v_start - gap), valid = [v_start, v_start + valid_weeks).
    Los bloques de validación avanzan hacia el final del periodo.
    """
    weeks = np.asarray(weeks)
    w_min, w_max = int(weeks.min()), int(weeks.max())
    last_start = w_max - valid_weeks + 1
    starts = [last_start - valid_weeks * i for i in range(n_folds)][::-1]

    for v_start in starts:
        train_end = v_start - gap_weeks
        if train_end <= w_min:
            continue
        train_idx = np.where(weeks < train_end)[0]
        valid_idx = np.where((weeks >= v_start) & (weeks < v_start + valid_weeks))[0]
        if len(train_idx) and len(valid_idx):
            yield train_idx, valid_idx
