"""Tablas anchas con dos registros por fila (credit_bureau_a_2): split y strict por registro."""

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from credit_risk.config import DropRowsRule, LeakageCfg, load_config
from credit_risk.data.aggregate import build_case_table, n_records_col
from credit_risk.data.leakage import apply_policies, validate_policy
from credit_risk.data.load import load_schema
from credit_risk.data.records import (
    expand_tables,
    logical_tables,
    physical_name,
    split_records,
    split_schema,
    validate_record_splits,
)

D = dt.date
ROOT = Path(__file__).resolve().parents[1]
FILL = "a55475b1"  # código de relleno de las categóricas cuando el registro no existe

SPLITS = {
    "a2": {
        "active": ["ya", "ma", "dpd_a", "role_aM"],
        "closed": ["yc", "mc", "dpd_c", "role_cM"],
    }
}


@pytest.fixture
def base():
    return pl.LazyFrame({"case_id": [1, 2], "date_decision": [D(2020, 6, 15), D(2020, 6, 15)]})


@pytest.fixture
def a2():
    """Decisión 2020-06 en ambos casos. Por fila (activo | cerrado):

    0: activo 2020-07 (posterior) | cerrado 2020-03 (previo)  ← la regla por fila perdía el cerrado
    1: activo 2020-05 (previo)    | cerrado 2020-08 (posterior)
    2: activo 2020-06 (mismo mes: se conserva) | —
    3: —                          | cerrado 2019-12 (previo)
    4: activo sin año/mes (solo DPD: no se puede fechar, se conserva) | —
    """
    return pl.LazyFrame(
        {
            "case_id": [1, 1, 1, 2, 2],
            "num_group1": [0, 0, 1, 0, 1],
            "num_group2": [0, 1, 0, 0, 0],
            "ya": [2020.0, 2020.0, 2020.0, None, None],
            "ma": [7.0, 5.0, 6.0, None, None],
            "dpd_a": [30.0, 0.0, 0.0, None, 5.0],
            "role_aM": ["x", "y", "x", FILL, "x"],
            "yc": [2020.0, 2020.0, None, 2019.0, None],
            "mc": [3.0, 8.0, None, 12.0, None],
            "dpd_c": [0.0, 60.0, None, 0.0, None],
            "role_cM": ["z", "z", FILL, "z", FILL],
        }
    )


def _policy(mode="strict") -> LeakageCfg:
    return LeakageCfg(
        mode=mode,
        year_month_dates={"a2_active": [("ya", "ma")], "a2_closed": [("yc", "mc")]},
        drop_rows_after={
            "a2_active": DropRowsRule(triggers_ym=[("ya", "ma")]),
            "a2_closed": DropRowsRule(triggers_ym=[("yc", "mc")]),
        },
    )


def _keys(lf: pl.LazyFrame) -> list[tuple]:
    return sorted(lf.select("case_id", "num_group1", "num_group2").collect().rows())


def test_split_keeps_only_rows_where_each_record_exists(a2):
    out = split_records(a2, "a2", SPLITS["a2"])
    assert set(out) == {"a2_active", "a2_closed"}
    assert out["a2_active"].collect_schema().names() == [
        "case_id",
        "num_group1",
        "num_group2",
        *SPLITS["a2"]["active"],
    ]
    # La categórica con relleno no prueba que el registro exista (fila 3 no es activa)
    assert _keys(out["a2_active"]) == [(1, 0, 0), (1, 0, 1), (1, 1, 0), (2, 1, 0)]
    assert _keys(out["a2_closed"]) == [(1, 0, 0), (1, 0, 1), (2, 0, 0)]


def test_strict_filters_each_record_by_its_own_month(a2, base):
    tables = expand_tables({"a2": a2}, SPLITS)
    clean = apply_policies(tables, base, _policy())
    # Activo: fuera solo la fila 0 (2020-07); se queda el mismo mes y el que no tiene fecha
    assert _keys(clean["a2_active"]) == [(1, 0, 1), (1, 1, 0), (2, 1, 0)]
    # Cerrado: fuera solo la fila 1 (2020-08); el cerrado de la fila 0 (2020-03) sobrevive
    assert _keys(clean["a2_closed"]) == [(1, 0, 0), (2, 0, 0)]
    # Todo lo que queda es anterior o igual al mes de decisión (meses relativos ≥ 0)
    for t, col in (("a2_active", "ya_months"), ("a2_closed", "yc_months")):
        months = clean[t].select(col).collect()[col].drop_nulls()
        assert (months >= 0).all()


def test_only_post_decision_months_are_dropped(a2, base):
    """Lo eliminado por strict coincide exactamente con los meses > decisión."""
    tables = expand_tables({"a2": a2}, SPLITS)
    clean = apply_policies(tables, base, _policy())
    dm = pl.col("date_decision").dt.year() * 12 + pl.col("date_decision").dt.month()
    for t, (y, m) in (("a2_active", ("ya", "ma")), ("a2_closed", ("yc", "mc"))):
        after = tables[t].join(base, on="case_id").filter(pl.col(y) * 12 + pl.col(m) > dm)
        dropped = set(_keys(tables[t])) - set(_keys(clean[t]))
        assert dropped == set(_keys(after))


def test_row_rule_on_physical_table_loses_previous_closed_month(a2, base):
    """Por qué se perdían meses cerrados: la regla por fila física los arrastraba."""
    row_rule = LeakageCfg(
        mode="strict",
        year_month_dates={"a2": [("ya", "ma"), ("yc", "mc")]},
        drop_rows_after={"a2": DropRowsRule(triggers_ym=[("ya", "ma"), ("yc", "mc")])},
    )
    old = apply_policies({"a2": a2}, base, row_rule)["a2"]
    lost = set(_keys(a2)) - set(_keys(old))
    assert (1, 0, 0) in lost  # cerrado 2020-03, anterior a la decisión, perdido
    new = apply_policies(expand_tables({"a2": a2}, SPLITS), base, _policy())
    assert (1, 0, 0) in _keys(new["a2_closed"])


def test_record_counts_per_logical_table(a2, base):
    clean = apply_policies(expand_tables({"a2": a2}, SPLITS), base, _policy())
    df = build_case_table(base, clean).collect().sort("case_id")
    assert df[n_records_col("a2_active")].to_list() == [2, 1]
    assert df[n_records_col("a2_closed")].to_list() == [1, 1]


def test_competition_keeps_every_record(a2, base):
    clean = apply_policies(expand_tables({"a2": a2}, SPLITS), base, _policy("competition"))
    assert clean["a2_active"].collect().height == 4
    assert clean["a2_closed"].collect().height == 3


def test_validate_record_splits_catches_gaps_and_overlaps():
    schema = {
        "a2": {
            "case_id": pl.Int64(),
            "num_group1": pl.Int64(),
            "num_group2": pl.Int64(),
            "x": pl.Float64(),
            "y": pl.Float64(),
            "zM": pl.String(),
        }
    }
    validate_record_splits({"a2": {"r1": ["x"], "r2": ["y", "zM"]}}, schema)
    with pytest.raises(ValueError, match="sin asignar"):
        validate_record_splits({"a2": {"r1": ["x"], "r2": ["y"]}}, schema)
    with pytest.raises(ValueError, match="duplicadas"):
        validate_record_splits({"a2": {"r1": ["x", "y"], "r2": ["y", "zM"]}}, schema)
    with pytest.raises(ValueError, match="inexistentes"):
        validate_record_splits({"a2": {"r1": ["x", "w"], "r2": ["y", "zM"]}}, schema)
    with pytest.raises(ValueError, match="presencia"):
        validate_record_splits({"a2": {"r1": ["x", "y"], "r2": ["zM"]}}, schema)


def test_split_schema_and_physical_name():
    schema = {
        "a2": {"case_id": pl.Int64(), "num_group1": pl.Int64(), "x": pl.Float64()},
        "b": {"case_id": pl.Int64()},
    }
    out = split_schema(schema, {"a2": {"r1": ["x"]}})
    assert set(out) == {"a2_r1", "b"}
    assert list(out["a2_r1"]) == ["case_id", "num_group1", "x"]
    assert physical_name("a2_r1", {"a2": {"r1": ["x"]}}) == "a2"
    assert physical_name("b", {"a2": {"r1": ["x"]}}) == "b"
    assert logical_tables(["b", "a2"], {"a2": {"r1": ["x"], "r2": []}}) == ["b", "a2_r1", "a2_r2"]


def test_repo_config_matches_schema_contract():
    """El split de base.yaml cubre credit_bureau_a_2 entera y la política cita tablas reales."""
    cfg = load_config(ROOT / "configs" / "base.yaml")
    schema = load_schema(ROOT / "artifacts" / "schema.json")
    validate_record_splits(cfg.data.record_splits, schema)
    validate_policy(cfg.leakage, split_schema(schema, cfg.data.record_splits))
    a2 = cfg.data.record_splits["credit_bureau_a_2"]
    assert ("pmts_year_1139T", "pmts_month_158T") in cfg.leakage.year_month_dates[
        "credit_bureau_a_2_active"
    ]
    assert {"pmts_year_1139T", "pmts_month_158T"} <= set(a2["active"])
    assert {"pmts_year_507T", "pmts_month_706T"} <= set(a2["closed"])
