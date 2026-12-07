import datetime as dt

import polars as pl
import pytest

from credit_risk.data.aggregate import aggregate_depth_table, build_case_table, presence_flag


@pytest.fixture
def base():
    return pl.LazyFrame({"case_id": [1, 2, 3], "date_decision": [dt.date(2020, 1, 1)] * 3})


def test_static_tables_joined_with_presence_flag(base):
    static = {
        "static_0": pl.LazyFrame({"case_id": [1, 2, 3], "a": [1.0, 2.0, 3.0]}),
        "static_cb_0": pl.LazyFrame({"case_id": [1, 3], "b": [5.0, 6.0]}),
    }
    df = build_case_table(base, {}, static_tables=static).collect().sort("case_id")
    assert presence_flag("static_cb_0") == "has_static_cb"
    assert df["has_static_cb"].to_list() == [1, 0, 1]
    assert df["b"].to_list() == [5.0, None, 6.0]
    assert df.height == 3  # left join: no se pierden ni duplican casos


def test_static_join_rejects_duplicate_case_ids(base):
    dup = {"static_cb_0": pl.LazyFrame({"case_id": [1, 1], "b": [5.0, 6.0]})}
    with pytest.raises(pl.exceptions.ComputeError):
        build_case_table(base, {}, static_tables=dup).collect()


def test_group_keys_are_not_aggregated_as_features(base):
    depth2 = pl.LazyFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 0, 0],
            "num_group2": [0, 1, 0],
            "x_1A": [1.0, 2.0, 3.0],
        }
    )
    cols = aggregate_depth_table(depth2, base, "t").collect_schema().names()
    assert not [c for c in cols if "num_group" in c]
    assert "t_x_1A_mean" in cols
