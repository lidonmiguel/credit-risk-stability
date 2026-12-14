"""API de scoring (semana 6) con el modelo de demostración: pipeline real, datos sintéticos.

El modelo se construye una vez por sesión (raw sintético → features → train → registro →
paquete), igual que en CI antes de la prueba con Docker.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("mlflow")
from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.serving import api  # noqa: E402
from credit_risk.serving.demo import FEATURES, build_demo, demo_config, request_for  # noqa: E402


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    pkg = build_demo(root, n=20_000)
    return root, pkg, json.loads((root / "request.json").read_text(encoding="utf-8"))


@pytest.fixture
def client(demo, monkeypatch):
    _, pkg, _ = demo
    monkeypatch.setenv("SERVING_DIR", str(pkg))
    api._load.cache_clear()
    yield TestClient(api.app)
    api._load.cache_clear()


def _raw_tables(root):
    """Registros crudos sintéticos de train (para formar peticiones de cualquier caso)."""
    raw = root / "raw" / "train"
    base = pl.read_parquet(raw / "train_base.parquet")
    tables = {t: pl.read_parquet(raw / f"train_{t}.parquet")
              for t in ("static_0", "person_1", "credit_bureau_a_1")}  # fmt: skip
    return base, {t: df.select([c for c in df.columns if df[c].null_count() < df.height])
                  for t, df in tables.items()}  # fmt: skip


def test_score_returns_pd_score_decision_reasons_and_model_version(client, demo):
    _, pkg, req = demo
    meta = json.loads((pkg / "serving.json").read_text(encoding="utf-8"))
    r = client.post("/score", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    c = body["cutoffs"]
    assert 0 <= body["pd"] <= 1
    expected = "aprobar" if body["pd"] <= c["approve_max_pd"] else (
        "denegar" if body["pd"] > c["decline_min_pd"] else "revisar")  # fmt: skip
    assert body["decision"] == expected
    assert len(body["reasons"]) <= meta["reason_codes"]
    assert all(x["shap"] > 0 and x["feature"] in FEATURES for x in body["reasons"])
    assert [x["rank"] for x in body["reasons"]] == list(range(1, len(body["reasons"]) + 1))
    assert body["model"]["alias"] == "champion" and body["model"]["version"] == "1"
    assert client.get("/health").json()["model"] == body["model"]


def test_serving_features_equal_training_features(demo):
    """Sin training/serving skew: las variables de la API son las del dataset de entrenamiento."""
    from credit_risk.models.train import load_feature_frame
    from credit_risk.serving.scorer import Scorer

    root, pkg, _ = demo
    s = Scorer(pkg)
    base, tables = _raw_tables(root)
    train = load_feature_frame(demo_config(root), FEATURES, "train").set_index("case_id")
    for case in [0, 1, 7, 123, 4567]:
        req = request_for(case, base, tables)
        x = s.features_for(case, pd.Timestamp(req["date_decision"]).date(), req["tables"])
        pd.testing.assert_series_equal(
            x.loc[case].astype(float), train.loc[case, FEATURES].astype(float), check_names=False
        )


def test_api_pd_equals_registry_pyfunc(client, demo):
    """La PD de la API es la del pyfunc del registro sobre las variables de entrenamiento."""
    import mlflow

    from credit_risk.models.train import load_feature_frame

    root, pkg, req = demo
    model = mlflow.pyfunc.load_model(str(pkg / "model"))
    x = load_feature_frame(demo_config(root), FEATURES, "train").set_index("case_id")
    expected = float(model.predict(x.loc[[req["case_id"]]].reset_index(drop=True))[0])
    assert client.post("/score", json=req).json()["pd"] == pytest.approx(expected, rel=1e-12)


def test_letter_reasons_use_neutral_wording_without_hiding(demo):
    """Carta = registro: la edad, cuando es motivo, sale con su redacción neutra (ADR-009)."""
    from credit_risk.models.train import load_feature_frame
    from credit_risk.serving.scorer import Scorer

    root, pkg, _ = demo
    s = Scorer(pkg)
    x = load_feature_frame(demo_config(root), FEATURES, "train").set_index("case_id").head(400)
    res = s.score_features(x[FEATURES])
    age = "person_1_birth_259D_days_max"
    with_age = [r for res_ in res for r in res_.reasons if r["feature"] == age]
    assert with_age, "en 400 casos la edad debería ser motivo alguna vez"
    assert {r["text"] for r in with_age} == {s.meta["reason_wording"][age]}


@pytest.mark.parametrize(
    "mutate, loc",
    [
        (lambda q: q["tables"].update(tabla_x=[{"a": 1}]), ["tabla_x"]),
        (lambda q: q["tables"]["static_0"][0].update(annuity_780AX=1.0), ["static_0", 0]),
        (lambda q: q["tables"]["static_0"][0].update(annuity_780A="mucho"), ["static_0"]),
        (lambda q: q["tables"]["person_1"][0].update(birth_259D="ayer"), ["person_1"]),
        (lambda q: q["tables"]["static_0"][0].update(case_id=999_999), ["static_0", 0]),
        (lambda q: q["tables"]["static_0"][0].update(target=1), ["static_0", 0]),
        (lambda q: q["tables"].update(base=[{"case_id": 0}]), ["base"]),
    ],
)
def test_contract_violations_are_422_with_location(client, demo, mutate, loc):
    req = copy.deepcopy(demo[2])
    mutate(req)
    r = client.post("/score", json=req)
    assert r.status_code == 422, r.text
    d = r.json()["detail"]
    assert d["type"] == "contract"
    assert any(e["loc"][: len(loc)] == loc for e in d["errors"]), d


def test_missing_required_data_is_rejected_not_scored(client, demo):
    """Sin static_0, la anualidad (nunca nula en desarrollo) falta: 422, no una PD inventada."""
    req = copy.deepcopy(demo[2])
    req["tables"].pop("static_0")
    r = client.post("/score", json=req)
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["type"] == "input_out_of_profile"
    assert {"annuity_780A", "credamount_770A"} <= {v["feature"] for v in d["violations"]}
    required = client.get("/contract").json()["required_features"]
    assert "annuity_780A" in required and "credit_bureau_a_1_dpdmax_139P_max" not in required


def test_optional_source_absent_is_scored(client, demo):
    """Sin buró (fuente opcional: ya falta en desarrollo) se puntúa con normalidad."""
    req = copy.deepcopy(demo[2])
    req["tables"].pop("credit_bureau_a_1", None)
    assert client.post("/score", json=req).status_code == 200


def test_request_extra_fields_and_bad_date_rejected(client, demo):
    req = copy.deepcopy(demo[2])
    assert client.post("/score", json={**req, "extra": 1}).status_code == 422
    assert client.post("/score", json={**req, "date_decision": "2020-13-01"}).status_code == 422


def test_unavailable_model_is_503(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVING_DIR", str(tmp_path / "no-existe"))
    api._load.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").status_code == 503
    api._load.cache_clear()


def test_package_records_registry_version_and_cutoffs(demo):
    _, pkg, _ = demo
    meta = json.loads((pkg / "serving.json").read_text(encoding="utf-8"))
    assert meta["registry"]["uri"] == "models:/credit-risk-pd/1"
    c = meta["cutoffs"]
    assert 0 < c["approve_max_pd"] < c["decline_min_pd"] < 1
    assert set(meta["input_check"]["null_profile"]) == set(FEATURES)
    assert np.isfinite(list(meta["score"].values())).all()
