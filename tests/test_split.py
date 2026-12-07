import numpy as np

from credit_risk.data.split import holdout_split, temporal_folds


def test_holdout_is_strictly_later():
    weeks = np.repeat(np.arange(100), 10)
    dev, oot = holdout_split(weeks, holdout_weeks=15)
    assert weeks[dev].max() < weeks[oot].min()
    assert len(np.unique(weeks[oot])) == 15


def test_folds_respect_time_and_gap():
    weeks = np.repeat(np.arange(80), 5)
    folds = list(temporal_folds(weeks, n_folds=4, valid_weeks=8, gap_weeks=2))
    assert len(folds) == 4
    for tr, va in folds:
        assert weeks[va].min() - weeks[tr].max() > 2  # embargo respetado
        assert len(np.intersect1d(tr, va)) == 0


def test_validation_blocks_move_forward():
    weeks = np.repeat(np.arange(80), 5)
    starts = [weeks[va].min() for _, va in temporal_folds(weeks, 4, 8, 2)]
    assert starts == sorted(starts)
