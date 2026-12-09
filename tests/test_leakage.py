"""Política anti-fuga (ADR-005): modos strict/competition, estado posterior y centinelas."""

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from credit_risk.config import DataCfg, DropRowsRule, LeakageCfg, NullIfAfterRule
from credit_risk.data.aggregate import build_case_table
from credit_risk.data.leakage import (
    SENTINEL_SUFFIX,
    apply_policies,
    apply_policy,
    sentinel_flag_columns,
    validate_policy,
)
from credit_risk.evaluation.metrics import wilson_interval
from credit_risk.features.build import ForbiddenFeatureError, select_model_features

D = dt.date
DECISION = D(2020, 6, 15)


@pytest.fixture
def base():
    return pl.LazyFrame({"case_id": [1, 2], "date_decision": [DECISION, DECISION]})


def _policy(mode="strict", **kw) -> LeakageCfg:
    defaults = dict(
        mode=mode,
        extraction_dates=["refresh_1D"],
        contractual_dates=["credend_2D"],
        year_month_dates={"bureau": [("dpdyear_3T", "dpdmonth_4T")]},
    )
    return LeakageCfg(**(defaults | kw))


@pytest.fixture
def bureau():
    return pl.LazyFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "refresh_1D": [D(2020, 6, 29)] * 3,  # sello de extracción (+14)
            "credend_2D": [
                D(2023, 1, 1),
                D(2090, 1, 1),
                D(2021, 1, 1),
            ],  # futuro legítimo / absurdo
            "event_5D": [
                D(2020, 6, 1),
                D(2020, 6, 20),
                D(1900, 1, 1),
            ],  # previa / posterior / centinela
            "dpdyear_3T": [2020.0, 2020.0, 2019.0],
            "dpdmonth_4T": [5.0, 7.0, 12.0],  # previo / posterior / previo
        }
    )


# ------------------------------------------------------------------ punto 1: modos
def test_strict_nulls_post_decision_events_and_relativizes(bureau, base):
    out = (
        apply_policy(bureau, base, "bureau", _policy("strict"))
        .collect()
        .sort("case_id", "num_group1")
    )
    assert out["event_5D_days"].to_list() == [14, None, None]  # posterior y centinela → nulo
    assert out["dpdyear_3T_months"].to_list() == [1, None, 6]  # 2020-07 > 2020-06 → nulo


def test_competition_keeps_window_values(bureau, base):
    out = (
        apply_policy(bureau, base, "bureau", _policy("competition"))
        .collect()
        .sort("case_id", "num_group1")
    )
    assert out["event_5D_days"].to_list() == [14, -5, None]  # la ventana +14 se conserva
    assert out["dpdyear_3T_months"].to_list() == [1, -1, 6]


@pytest.mark.parametrize("mode", ["strict", "competition"])
def test_no_absolute_time_survives_either_mode(bureau, base, mode):
    out = apply_policy(bureau, base, "bureau", _policy(mode)).collect()
    assert not [c for c, t in out.schema.items() if t == pl.Date]
    for gone in ("refresh_1D", "refresh_1D_days", "date_decision", "dpdyear_3T", "dpdmonth_4T"):
        assert gone not in out.columns
    # contractual: futuro legítimo conservado (días negativos), > horizonte → nulo
    assert sorted(out["credend_2D_days"].to_list(), key=lambda v: (v is None, v)) == [
        -930,
        -200,
        None,
    ]


def test_strict_drops_late_parent_rows_and_their_children(base):
    policy = _policy(
        "strict",
        extraction_dates=[],
        contractual_dates=[],
        year_month_dates={},
        drop_rows_after={
            "applprev_1": DropRowsRule(date_col="created_1D", children=["applprev_2"])
        },
    )
    parent = pl.LazyFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "created_1D": [D(2020, 1, 1), D(2020, 6, 20), None],
        }
    )
    child = pl.LazyFrame(
        {
            "case_id": [1, 1, 1, 2],
            "num_group1": [0, 1, 1, 0],
            "num_group2": [0, 0, 1, 0],
            "x_1M": ["a", "b", "c", "d"],
        }
    )
    out = apply_policies({"applprev_1": parent, "applprev_2": child}, base, policy)
    p = out["applprev_1"].collect().sort("case_id", "num_group1")
    c = out["applprev_2"].collect().sort("case_id", "num_group1", "num_group2")
    assert p["num_group1"].to_list() == [0, 0]  # posterior fuera; sin fecha se conserva
    assert c["x_1M"].to_list() == ["a", "d"]  # hijas del padre descartado también fuera

    comp = apply_policies(
        {"applprev_1": parent, "applprev_2": child},
        base,
        policy.model_copy(update={"mode": "competition"}),
    )
    assert comp["applprev_1"].collect().height == 3
    assert comp["applprev_2"].collect().height == 4


# ------------------------------------------------------------------ punto 2: estado posterior
@pytest.fixture
def state_policy():
    return _policy(
        "strict",
        extraction_dates=[],
        contractual_dates=["credend_2D"],
        year_month_dates={"bureau": [("dpdyear_3T", "dpdmonth_4T")]},
        null_if_after={
            "bureau": [
                NullIfAfterRule(
                    triggers=["overduedate_6D"],
                    triggers_ym=[("dpdyear_3T", "dpdmonth_4T")],
                    columns=["dpdmax_7P", "overdue_8A"],
                )
            ]
        },
    )


@pytest.fixture
def state_rows():
    return pl.LazyFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "overduedate_6D": [
                D(2020, 6, 20),
                D(2020, 1, 1),
                D(2020, 1, 1),
            ],  # posterior/previo/previo
            "dpdyear_3T": [2020.0, 2020.0, 2020.0],
            "dpdmonth_4T": [1.0, 1.0, 8.0],  # previo / previo / posterior
            "dpdmax_7P": [30.0, 5.0, 60.0],
            "overdue_8A": [100.0, 0.0, 900.0],
            "credamount_9A": [1000.0, 2000.0, 3000.0],  # atributo contractual
            "credend_2D": [D(2022, 1, 1)] * 3,
        }
    )


def test_state_fields_nulled_when_any_trigger_is_after_decision(state_rows, base, state_policy):
    out = (
        apply_policy(state_rows, base, "bureau", state_policy)
        .collect()
        .sort("case_id", "num_group1")
    )
    # fila 0: trigger de fecha posterior; fila 2: trigger año/mes posterior
    assert out["dpdmax_7P"].to_list() == [None, 5.0, None]
    assert out["overdue_8A"].to_list() == [None, 0.0, None]
    assert out["overduedate_6D_days"].to_list() == [None, 166, None]  # el propio disparador también
    # atributos contractuales intactos en todas las filas
    assert out["credamount_9A"].to_list() == [1000.0, 2000.0, 3000.0]
    assert out["credend_2D_days"].null_count() == 0
    assert out.height == 3  # se anula el estado, no se descarta la fila


def test_state_rule_inactive_in_competition(state_rows, base, state_policy):
    comp = state_policy.model_copy(update={"mode": "competition"})
    out = apply_policy(state_rows, base, "bureau", comp).collect().sort("case_id", "num_group1")
    assert out["dpdmax_7P"].to_list() == [30.0, 5.0, 60.0]


# ------------------------------------------------------------------ punto 4: centinelas
def test_sentinel_flag_threshold_on_train():
    policy = _policy(sentinel_flag_min_rate=0.01, year_month_dates={})
    common = [D(2020, 1, 1)] * 99
    tables = {
        "t": pl.LazyFrame(
            {
                "case_id": range(100),
                "a_1D": [D(1900, 1, 1), *common],  # 1 % → sin flag
                "b_2D": [D(1900, 1, 1)] * 2 + common[:98],
            }
        ),  # 2 % → flag
    }
    assert sentinel_flag_columns(tables, policy) == {"t": ["b_2D"]}


def test_sentinel_to_null_with_presence_flag(base):
    policy = _policy(
        extraction_dates=[], contractual_dates=[], year_month_dates={"t": [("y_1T", "m_2T")]}
    )
    lf = pl.LazyFrame(
        {
            "case_id": [1, 2],
            "b_2D": [D(1900, 1, 1), D(2020, 1, 1)],
            "y_1T": [1900.0, 2020.0],
            "m_2T": [1.0, 1.0],
        }
    )
    out = (
        apply_policy(lf, base, "t", policy, sentinel_flags=["b_2D", "y_1T"])
        .collect()
        .sort("case_id")
    )
    assert out[f"b_2D{SENTINEL_SUFFIX}"].to_list() == [1, 0]
    assert out[f"y_1T{SENTINEL_SUFFIX}"].to_list() == [1, 0]
    assert out["b_2D_days"].to_list() == [None, 166]
    assert out["y_1T_months"].to_list() == [None, 5]
    # sin flags decididos en train, no se crea la columna (train/test/API idénticos)
    plain = apply_policy(lf, base, "t", policy).collect()
    assert not [c for c in plain.columns if c.endswith(SENTINEL_SUFFIX)]


# ------------------------------------------------------------------ contrato y guard
def test_validate_policy_rejects_unknown_columns():
    schema = {"bureau": {"case_id": pl.Int64, "credend_2D": pl.Date}}
    validate_policy(_policy(extraction_dates=[], year_month_dates={}), schema)
    with pytest.raises(ValueError, match="dpdyear_3T"):
        validate_policy(_policy(extraction_dates=[]), schema)


def test_real_policy_matches_schema_contract():
    from pathlib import Path

    from credit_risk.config import load_config
    from credit_risk.data.load import load_schema
    from credit_risk.data.records import split_schema

    cfg = load_config("configs/base.yaml")
    if not Path(cfg.paths.schema_path).is_file():
        pytest.skip("sin artifacts/schema.json")
    schema = split_schema(load_schema(cfg.paths.schema_path), cfg.data.record_splits)
    validate_policy(cfg.leakage, schema)


def test_guard_rejects_absolute_time_features():
    data, policy = DataCfg(), _policy()
    ok = pd.DataFrame(
        {
            "case_id": [1],
            "target": [0],
            "WEEK_NUM": [3],
            "MONTH": [201901],
            "date_decision": [D(2019, 1, 1)],
            "x_days": [10],
        }
    )
    assert select_model_features(ok, data, policy) == ["x_days"]
    for bad in (
        {"x_1D": [D(2019, 1, 1)]},
        {"dpdyear_3T": [2019.0]},
        {"ts": pd.to_datetime(["2019-01-01"])},
    ):
        with pytest.raises(ForbiddenFeatureError):
            select_model_features(ok.assign(**bad), data, policy)


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(np.array([5, 0]), np.array([10, 10]))
    np.testing.assert_allclose(lo, [0.2366, 0.0], atol=1e-4)
    np.testing.assert_allclose(hi, [0.7634, 0.2775], atol=1e-4)


# --------------------------------------------------------- descarte de filas (a_2, Hacienda)
def _drop_policy(mode="strict", **rules) -> LeakageCfg:
    return LeakageCfg(mode=mode, drop_rows_after=rules)


@pytest.fixture
def payments():
    # decisión 2020-06; fila 0: activo previo; 1: activo posterior; 2: cerrado posterior;
    # 3: sin meses informados (se conserva); caso 2: todo previo
    return pl.LazyFrame(
        {
            "case_id": [1, 1, 1, 1, 2],
            "num_group1": [0, 0, 1, 1, 0],
            "num_group2": [0, 1, 0, 1, 0],
            "ya": [2020.0, 2020.0, None, None, 2019.0],
            "ma": [5.0, 7.0, None, None, 1.0],
            "yc": [None, None, 2021.0, None, 2018.0],
            "mc": [None, None, 1.0, None, 3.0],
            "dpd": [0.0, 30.0, 5.0, None, 0.0],
        }
    )


def test_strict_drops_rows_with_any_post_decision_trigger(payments, base):
    # Mecanismo genérico (varios disparadores por fila). a_2 real: tablas lógicas, test_records
    rule = DropRowsRule(triggers_ym=[("ya", "ma"), ("yc", "mc")])
    pol = _drop_policy(credit_bureau_a_2=rule)
    out = apply_policy(payments, base, "credit_bureau_a_2", pol).collect()
    assert sorted(out.select("case_id", "num_group1", "num_group2").rows()) == [
        (1, 0, 0),
        (1, 1, 1),
        (2, 0, 0),
    ]
    # los recuentos de agregación ya no ven los meses futuros
    agg = build_case_table(base, {"pmts": apply_policy(payments, base, "credit_bureau_a_2", pol)})
    assert agg.collect().sort("case_id")["pmts_n_records"].to_list() == [2, 1]

    comp = pol.model_copy(update={"mode": "competition"})
    assert apply_policy(payments, base, "credit_bureau_a_2", comp).collect().height == 5


def test_tax_rows_filtered_by_their_own_event_date(base):
    tax = pl.LazyFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "deduction_1D": [D(2020, 6, 1), D(2020, 6, 20), None],
            "amount_2A": [100.0, 200.0, 300.0],
        }
    )
    pol = _drop_policy(tax_registry_b_1=DropRowsRule(date_col="deduction_1D"))
    out = apply_policy(tax, base, "tax_registry_b_1", pol).collect().sort("case_id")
    assert out["amount_2A"].to_list() == [100.0, 300.0]


def test_drop_rule_requires_a_trigger():
    with pytest.raises(ValueError, match="date_col o triggers_ym"):
        DropRowsRule(children=["x"])
