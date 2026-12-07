"""Contrato de esquema del loader, con parquet sintéticos que reproducen los datos reales."""

import datetime as dt

import polars as pl
import pytest

from credit_risk.data.load import (
    build_schema,
    load_schema,
    save_schema,
    scan_base,
    scan_table,
    table_files,
)


def _write(raw, split, name, df: pl.DataFrame):
    (raw / split).mkdir(parents=True, exist_ok=True)
    df.write_parquet(raw / split / f"{split}_{name}.parquet")


@pytest.fixture
def raw(tmp_path):
    r = tmp_path / "parquet_files"
    # base: target solo en train
    _write(
        r,
        "train",
        "base",
        pl.DataFrame(
            {
                "case_id": [1, 2],
                "date_decision": ["2019-01-03", "2019-01-04"],
                "MONTH": [201901, 201901],
                "WEEK_NUM": [0, 0],
                "target": [0, 1],
            }
        ),
    )
    _write(
        r,
        "test",
        "base",
        pl.DataFrame(
            {
                "case_id": [9],
                "date_decision": ["2020-10-19"],
                "MONTH": [202010],
                "WEEK_NUM": [91],
            }
        ),
    )
    # depth 1 en dos trozos con esquemas distintos, como en los datos reales
    _write(
        r,
        "train",
        "credit_bureau_a_1_0",
        pl.DataFrame(
            {
                "case_id": [1, 1],
                "num_group1": [0, 1],
                "dateofcredstart_739D": ["2018-05-01", None],
                "incometype_1044T": ["SALARIED", "PENSION"],
                "amount_416A": [100.0, 200.0],
            }
        ),
    )
    _write(
        r,
        "train",
        "credit_bureau_a_1_1",
        pl.DataFrame(
            {
                "case_id": [2],
                "num_group1": [0.0],  # Float64 en este trozo
                "dateofcredstart_739D": pl.Series([None], dtype=pl.Null),
                "incometype_1044T": pl.Series([None], dtype=pl.Null),
                "amount_416A": [300.0],
            }
        ),
    )
    # tabla de test sin filas y con todas las columnas tipadas Null (tax_registry_c_1)
    _write(
        r,
        "train",
        "tax_registry_c_1",
        pl.DataFrame(
            {
                "case_id": [1],
                "num_group1": [0],
                "employername_160M": ["a1b2"],
                "pmtamount_36A": [50.0],
                "processingdate_168D": ["2019-01-01"],
            }
        ),
    )
    _write(
        r,
        "test",
        "tax_registry_c_1",
        pl.DataFrame(
            schema={
                c: pl.Null
                for c in (
                    "case_id",
                    "num_group1",
                    "employername_160M",
                    "pmtamount_36A",
                    "processingdate_168D",
                )
            }
        ),
    )
    return r


def test_chunks_with_different_dtypes_are_unified(raw):
    df = scan_table(raw, "train", "credit_bureau_a_1").collect()
    assert df.schema["num_group1"] == pl.Int64
    assert df.schema["dateofcredstart_739D"] == pl.Date
    assert df.height == 3
    assert df["dateofcredstart_739D"].to_list() == [dt.date(2018, 5, 1), None, None]


def test_text_columns_with_numeric_suffix_are_preserved(raw):
    # El loader anterior convertía *T/*L de texto a Float64 → todo nulo
    s = scan_table(raw, "train", "credit_bureau_a_1").collect()["incometype_1044T"]
    assert s.dtype == pl.String
    assert s.to_list() == ["SALARIED", "PENSION", None]


def test_empty_test_table_returns_contract_schema(raw):
    train = scan_table(raw, "train", "tax_registry_c_1")
    test = scan_table(raw, "test", "tax_registry_c_1").collect()
    assert test.height == 0
    assert test.schema == train.collect_schema()
    assert test.schema["processingdate_168D"] == pl.Date


def test_target_is_not_invented_in_test(raw):
    assert "target" in scan_base(raw, "train").collect_schema()
    assert "target" not in scan_base(raw, "test").collect_schema()


def test_schema_roundtrip_and_applied_to_test(raw, tmp_path):
    schema = build_schema(raw, ["base", "credit_bureau_a_1", "tax_registry_c_1"])
    path = save_schema(schema, tmp_path / "artifacts" / "schema.json")
    loaded = load_schema(path)
    assert loaded == schema
    # columna extra en test → se descarta; columna ausente → nula con el tipo del contrato
    _write(
        raw,
        "test",
        "credit_bureau_a_1",
        pl.DataFrame(
            {
                "case_id": [9],
                "num_group1": [0],
                "amount_416A": [1.0],
                "unexpected_1A": [1.0],
            }
        ),
    )
    df = scan_table(raw, "test", "credit_bureau_a_1", loaded["credit_bureau_a_1"]).collect()
    assert list(df.columns) == list(loaded["credit_bureau_a_1"])
    assert df.schema["dateofcredstart_739D"] == pl.Date
    assert df["incometype_1044T"].null_count() == 1


def test_out_of_contract_values_fail_loudly(raw):
    schema = build_schema(raw, ["credit_bureau_a_1"])["credit_bureau_a_1"]
    _write(
        raw,
        "test",
        "credit_bureau_a_1",
        pl.DataFrame(
            {
                "case_id": [9],
                "num_group1": [0],
                "amount_416A": ["no-numérico"],
            }
        ),
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        scan_table(raw, "test", "credit_bureau_a_1", schema).collect()


def test_numeric_dates_accept_only_nulls(raw):
    schema = build_schema(raw, ["tax_registry_c_1"])["tax_registry_c_1"]
    base = {"case_id": [9], "num_group1": [0], "pmtamount_36A": [1.0]}
    _write(
        raw,
        "test",
        "tax_registry_c_1",
        pl.DataFrame(base | {"processingdate_168D": pl.Series([None], dtype=pl.Float64)}),
    )
    df = scan_table(raw, "test", "tax_registry_c_1", schema).collect()
    assert df["processingdate_168D"].dtype == pl.Date
    _write(raw, "test", "tax_registry_c_1", pl.DataFrame(base | {"processingdate_168D": [17000.0]}))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        scan_table(raw, "test", "tax_registry_c_1", schema).collect()


def test_table_files_exact_pattern_and_chunk_order(tmp_path):
    d = tmp_path / "train"
    d.mkdir()
    for name in (
        "credit_bureau_a_1_0",
        "credit_bureau_a_1_2",
        "credit_bureau_a_1_10",
        "credit_bureau_a_10",
        "static_0_0",
        "static_cb_0",
    ):
        (d / f"train_{name}.parquet").touch()
    files = [f.name for f in table_files(tmp_path, "train", "credit_bureau_a_1")]
    assert files == [
        "train_credit_bureau_a_1_0.parquet",
        "train_credit_bureau_a_1_2.parquet",
        "train_credit_bureau_a_1_10.parquet",
    ]
    assert [f.name for f in table_files(tmp_path, "train", "static_0")] == [
        "train_static_0_0.parquet"
    ]


def test_scan_is_lazy(raw):
    assert isinstance(scan_table(raw, "train", "credit_bureau_a_1"), pl.LazyFrame)


def test_missing_table_raises(raw):
    with pytest.raises(FileNotFoundError):
        scan_table(raw, "train", "deposit_1")
