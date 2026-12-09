import datetime as dt
from types import SimpleNamespace

import polars as pl
import pytest

from credit_risk.data.aggregate import (
    aggregate_depth_table,
    aggregate_two_level,
    build_case_table,
    null_missing_codes,
    presence_flag,
)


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
    cols = aggregate_depth_table(depth2, "t").collect_schema().names()
    assert not [c for c in cols if "num_group" in c]
    assert "t_x_1A_mean" in cols


def test_booleans_aggregated_and_missing_history_is_null(base):
    depth = pl.LazyFrame({"case_id": [1, 1], "num_group1": [0, 1], "flag_1L": [True, False]})
    df = build_case_table(base, {"t": depth}).collect().sort("case_id")
    assert df["t_flag_1L_mean"].to_list() == [0.5, None, None]
    # sin registros en la fuente = desconocido (no 0): no se distingue "sin historial" de
    # "fuente no disponible", y con 0 el recuento sería un reloj invisible para R4
    assert df["t_n_records"].to_list() == [2, None, None]


def test_windows_only_with_explicit_reference_column(base):
    depth = pl.LazyFrame({"case_id": [1, 1], "x_1A": [1.0, 3.0], "ref_days": [10, 300]})
    no_win = aggregate_depth_table(depth, "t").collect_schema().names()
    assert not [c for c in no_win if "last" in c and "m" in c.split("_")[-1]]
    win = aggregate_depth_table(depth, "t", window_col="ref_days").collect()
    assert win["t_n_last6m"].to_list() == [1]
    assert win["t_x_1A_mean_last6m"].to_list() == [1.0]


# --------------------------------------------------------------------------- dos niveles
def _payments() -> pl.LazyFrame:
    """Caso 1: contrato 0 con 3 meses (DPD 0, 5, 0) y contrato 1 con 1 mes (DPD 30).
    Caso 2: un contrato sin incidencias. ``months`` = antigüedad respecto a la decisión."""
    return pl.LazyFrame(
        {
            "case_id": [1, 1, 1, 1, 2, 2],
            "num_group1": [0, 0, 0, 1, 0, 0],
            "num_group2": [0, 1, 2, 0, 0, 1],
            "dpd": [0.0, 5.0, 0.0, 30.0, 0.0, 0.0],
            "months": [1.0, 3.0, 20.0, 15.0, 2.0, 4.0],
            "role_M": ["x", "a55475b1", "y", "a55475b1", "a55475b1", "a55475b1"],
        }
    )


def _two_level(**kw) -> pl.DataFrame:
    spec = {"time_col": "months", "flag_cols": ["dpd"], "windows": [12]} | kw
    return aggregate_two_level(_payments(), "t", **spec).collect().sort("case_id")


def test_two_level_summarises_contracts_before_cases():
    out = _two_level()
    c1 = out.row(0, named=True)
    assert c1["t_n_groups"] == 2 and c1["t_n_records"] == 4
    assert c1["t_dpd_max_max"] == 30.0
    # media por contrato (5/3 y 30) y después media de contratos: no la media de las 4 filas
    assert c1["t_dpd_mean_mean"] == pytest.approx((5 / 3 + 30) / 2)
    assert c1["t_dpd_pos_share_mean"] == pytest.approx((1 / 3 + 1) / 2)
    assert c1["t_dpd_n_groups_pos"] == 2
    assert c1["t_months_max_max"] == 20.0 and c1["t_months_min_mean"] == pytest.approx(8.0)


def test_two_level_recency_and_window_of_incidents():
    out = _two_level()
    c1, c2 = out.row(0, named=True), out.row(1, named=True)
    # última incidencia: contrato 0 hace 3 meses, contrato 1 hace 15
    assert c1["t_dpd_last_pos_max"] == 15.0 and c1["t_dpd_last_pos_mean"] == pytest.approx(9.0)
    # máximo en los últimos 12 meses: 5 en el contrato 0; el contrato 1 no tiene meses recientes
    assert c1["t_dpd_max_w12_max"] == 5.0
    # sin incidencias: recencia nula (no 0, que sería "incidencia este mes")
    assert c2["t_dpd_last_pos_max"] is None and c2["t_dpd_n_groups_pos"] == 0


def test_two_level_missing_codes_are_not_a_category():
    raw = aggregate_two_level(_payments(), "t").collect().sort("case_id")
    clean = (
        aggregate_two_level(null_missing_codes(_payments(), ["a55475b1"]), "t")
        .collect()
        .sort("case_id")
    )
    assert raw["t_role_M_nunique_max"].to_list() == [3, 1]  # el relleno cuenta como valor
    assert clean["t_role_M_nunique_max"].to_list() == [2, 0]


def test_two_level_rejects_unknown_spec_columns():
    with pytest.raises(KeyError, match="inexistentes"):
        aggregate_two_level(_payments(), "t", time_col="nope")


def test_case_table_routes_depth2_and_leaves_counts_null(base):
    spec = SimpleNamespace(group_col="num_group1", time_col="months", flag_cols=["dpd"], windows=[])
    out = (
        build_case_table(
            base,
            {"t": _payments(), "d1": _payments().drop("num_group2")},
            two_level={"t": spec},
            missing_codes=["a55475b1"],
        )
        .collect()
        .sort("case_id")
    )
    assert "t_dpd_max_max" in out.columns and "t_dpd_max" not in out.columns  # dos niveles
    assert "d1_dpd_max" in out.columns  # d1 no está en two_level: un nivel
    no_hist = out.filter(~pl.col("case_id").is_in([1, 2]))
    assert no_hist["t_n_groups"].is_null().all() and no_hist["t_n_records"].is_null().all()
    assert out.schema["t_dpd_max_max"] == pl.Float32


# --------------------------------------------------------------------------- recuentos
def _records_by_type():
    """Tabla física con dos tipos de registro (como credit_bureau_a_2 activos/cerrados).

    - caso 1: 2 registros activos y 1 cerrado;
    - caso 2: solo activos (el subconjunto de cerrados queda vacío);
    - caso 3: tenía un registro cerrado, pero ``strict`` lo descartó (posterior a la decisión);
    - caso 4: no aparece en la tabla física.
    """
    physical = pl.LazyFrame(
        {
            "case_id": [1, 1, 1, 2, 3],
            "num_group1": [0, 1, 2, 0, 0],
            "act": [1.0, 2.0, None, 5.0, None],
            "clo": [None, None, 7.0, None, 9.0],
        }
    )
    active = physical.filter(pl.col("act").is_not_null()).select("case_id", "num_group1", "act")
    closed = physical.filter(pl.col("clo").is_not_null()).select("case_id", "num_group1", "clo")
    closed_strict = closed.filter(pl.col("case_id") != 3)  # política strict
    ids = physical.select("case_id")
    return {"t_active": active, "t_closed": closed_strict}, {"t_active": ids, "t_closed": ids}


def test_counts_zero_when_case_is_in_source_but_subset_is_empty():
    base = pl.LazyFrame({"case_id": [1, 2, 3, 4]})
    tables, ids = _records_by_type()
    out = build_case_table(base, tables, source_ids=ids).collect().sort("case_id")
    # caso 2: está en la fuente pero no tiene cerrados → 0 (se consultó y no hay)
    # caso 3: su único cerrado lo descarta strict → 0
    assert out["t_closed_n_records"].to_list() == [1, 0, 0, None]
    assert out["t_active_n_records"].to_list() == [2, 1, 0, None]
    # los agregados no-recuento siguen nulos sin registros
    assert out["t_closed_clo_max"].to_list() == [7.0, None, None, None]


def test_counts_null_when_case_absent_from_source():
    base = pl.LazyFrame({"case_id": [1, 2, 3, 4]})
    tables, ids = _records_by_type()
    out = build_case_table(base, tables, source_ids=ids).collect().sort("case_id")
    # caso 4: no aparece en la tabla física → desconocido, no 0
    assert out.filter(pl.col("case_id") == 4)["t_closed_n_records"].item() is None
    # sin source_ids no hay forma de distinguir: todos los ausentes quedan nulos
    plain = build_case_table(base, tables).collect().sort("case_id")
    assert plain["t_closed_n_records"].to_list() == [1, None, None, None]


def test_two_level_counts_follow_the_same_rule():
    base = pl.LazyFrame({"case_id": [1, 2, 3, 4]})
    tables, ids = _records_by_type()
    spec = SimpleNamespace(group_col="num_group1", time_col=None, flag_cols=["clo"], windows=[])
    out = (
        build_case_table(base, tables, two_level={"t_closed": spec}, source_ids=ids)
        .collect()
        .sort("case_id")
    )
    assert out["t_closed_n_groups"].to_list() == [1, 0, 0, None]
    assert out["t_closed_clo_n_groups_pos"].to_list() == [1, 0, 0, None]
