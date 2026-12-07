import datetime as dt

import polars as pl
import pytest

from credit_risk.data import profile as prof

D = dt.date


@pytest.fixture
def base():
    return pl.LazyFrame(
        {
            "case_id": [1, 2, 3, 4],
            "date_decision": [D(2020, 1, 10)] * 4,
            "WEEK_NUM": [0, 0, 1, 1],
            "target": [1, 0, 0, 0],
        }
    )


def test_base_overview_and_weekly(base):
    o = prof.base_overview(base)
    assert o["rows"] == 4 and o["n_weeks"] == 2 and o["default_rate"] == pytest.approx(0.25)
    w = prof.weekly_default(base)
    assert w["n_cases"].to_list() == [2, 2]
    assert w["default_rate"].to_list() == [0.5, 0.0]


def test_table_overview_rows_per_case():
    lf = pl.LazyFrame({"case_id": [1, 1, 1, 2]})
    o = prof.table_overview(lf)
    assert (o["rows"], o["cases"], o["rows_per_case_max"]) == (4, 2, 3)
    assert o["rows_per_case_mean"] == pytest.approx(2.0)


def test_null_rates_sorted_and_keys_excluded():
    lf = pl.LazyFrame({"case_id": [1, 2], "a_1A": [None, 1.0], "b_2M": [None, None]})
    r = prof.null_rates(lf, top=None)
    assert r["column"].to_list() == ["b_2M", "a_1A"]
    assert r["null_rate"].to_list() == [1.0, 0.5]
    assert r["suffix"].to_list() == ["M", "A"]


def test_suffix_counts():
    schema = {"t": {"case_id": pl.Int64, "x_1A": pl.Float64, "y_2D": pl.Date, "z": pl.String}}
    r = prof.suffix_counts(schema).row(0, named=True)
    assert (r["A"], r["D"], r["sin_sufijo"], r["total"]) == (1, 1, 1, 4)


def test_leakage_report_counts_records_after_decision(base):
    tbl = pl.LazyFrame(
        {
            "case_id": [1, 1, 2, 3],
            "ev_1D": [D(2020, 1, 24), D(2020, 1, 1), D(2020, 1, 11), D(1900, 1, 1)],
        }
    )
    r = prof.leakage_report(tbl, base, ["ev_1D"]).row(0, named=True)
    assert r["n_after"] == 2 and r["pct_after"] == pytest.approx(0.5)
    assert r["pct_cases_after"] == pytest.approx(2 / 3)
    assert r["max_days_after"] == 14 and r["pct_at_lag"] == pytest.approx(0.25)
    assert r["n_sentinel"] == 1


def test_event_date_risk_buckets_use_latest_record(base):
    tbl = pl.LazyFrame(
        {
            "case_id": [1, 1, 2, 3],
            # caso 1: el registro más reciente es posterior → "después"
            "ev_1D": [D(2019, 1, 1), D(2020, 1, 12), D(2020, 1, 5), D(2019, 1, 1)],
        }
    )
    r = prof.event_date_risk(tbl, base, "ev_1D")
    got = dict(zip(r["bucket"], r["n_cases"], strict=True))
    assert got == {"1..14 días después": 1, "0..14 días antes": 1, ">60 días antes": 1}
    assert r.filter(pl.col("bucket") == "1..14 días después")["default_rate"][0] == 1.0
