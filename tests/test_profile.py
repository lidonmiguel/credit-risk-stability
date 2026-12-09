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


def test_year_month_pairing_detects_crossed_pairs():
    lf = pl.LazyFrame(
        {"y_a": [2020.0, None], "m_a": [1.0, None], "y_b": [2020.0, 2019.0], "m_b": [None, 3.0]}
    )
    out = prof.year_month_pairing(lf, [("y_a", "m_a"), ("y_b", "m_b")])
    assert out["consistent"].to_list() == [True, False]


def test_ym_state_risk_splits_before_and_after(base):
    # decisión 2020-01: caso 1 con DPD en 2020-02 (posterior); caso 2 con DPD en 2019-12
    lf = pl.LazyFrame(
        {
            "case_id": [1, 1, 2, 3],
            "y": [2019.0, 2020.0, 2019.0, 2019.0],
            "m": [12.0, 2.0, 12.0, 11.0],
            "dpd": [0.0, 30.0, 5.0, 0.0],
        }
    )
    out = prof.ym_state_risk(lf, base, "y", "m", "dpd")
    cell = {(r["state_before"], r["state_after"]): r for r in out.iter_rows(named=True)}
    assert cell[(False, True)]["n_cases"] == 1 and cell[(False, True)]["defaults"] == 1
    assert cell[(True, False)]["n_cases"] == 1
    assert cell[(False, False)]["n_cases"] == 1
    assert {"ci_low", "ci_high"} <= set(out.columns)


def test_policy_impact_maps_dates_to_relative_columns():
    raw = pl.LazyFrame(
        {
            "case_id": [1, 2, 3],
            "x_1D": [D(2020, 1, 1), None, D(2020, 1, 2)],
            "stamp_2D": [D(2020, 1, 1)] * 3,
        }
    )
    clean = pl.LazyFrame({"case_id": [1, 2], "x_1D_days": [10, None]})
    out = prof.policy_impact(raw, clean)
    r = {row["column"]: row for row in out.iter_rows(named=True)}
    assert r["__rows"]["non_null_raw"] == 3 and r["__rows"]["non_null_clean"] == 2
    assert r["x_1D"]["n_removed"] == 1
    assert r["stamp_2D"]["non_null_clean"] is None  # sello de extracción eliminado


def test_quartile_default_spread_ranks_informative_variable():
    n = 400
    base = pl.LazyFrame({"case_id": range(n), "target": [int(i >= 300) for i in range(n)]})
    table = pl.LazyFrame(
        {
            "case_id": range(n),
            "risky": [float(i) for i in range(n)],  # Q4 = todos los impagos
            "noise": [float(i % 7) for i in range(n)],
            "binary": [i % 2 for i in range(n)],  # < min_unique: excluida
            "sparse": [float(i) if i < 200 else None for i in range(n)],
        }
    )
    summary, detail = prof.quartile_default_spread(table, base)
    assert summary["column"][0] == "risky"
    assert summary.filter(pl.col("column") == "risky")["spread"][0] == pytest.approx(1.0)
    assert "binary" not in summary["column"].to_list()
    sparse = summary.filter(pl.col("column") == "sparse")
    assert sparse["null_share"][0] == pytest.approx(0.5)
    assert sparse["null_rate"][0] == pytest.approx(0.5)  # 100 de 200 nulos son impagos
    assert set(detail.filter(pl.col("column") == "risky")["bucket"]) == {"Q1", "Q2", "Q3", "Q4"}


def test_ym_months_after_by_week(base):
    lf = pl.LazyFrame({"case_id": [1, 1, 3], "y": [2020.0, 2020.0, 2019.0], "m": [3.0, 1.0, 6.0]})
    out = prof.ym_months_after_by_week(lf, base, "y", "m")
    w0 = out.filter(pl.col("week_from") == 0).row(0, named=True)
    assert w0["n_cases"] == 2 and w0["pct_cases_after"] == 0.5 and w0["max_months_after"] == 2
    assert w0["mean_months_after"] == 1.0  # caso 1: 2 meses; caso 3: anterior → 0
