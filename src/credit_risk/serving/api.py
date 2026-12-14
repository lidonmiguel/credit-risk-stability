"""API de scoring con el modelo de un alias del registro (paquete de ``export-serving``).

Arranque::

    credit-risk export-serving --alias champion --out serving_model
    SERVING_DIR=serving_model uvicorn credit_risk.serving.api:app --port 8000

Errores (siempre explícitos; nada se puntúa en silencio):

- **422 ``contract``:** tabla o columna desconocida, tipo no convertible o ``case_id``
  incoherente, con la ruta de cada error (validación contra ``schema.json``).
- **422 ``input_out_of_profile``:** falta una variable que en desarrollo nunca falta
  (control de entrada, ``monitoring.input_checks``).
- **503:** no hay paquete de modelo cargable.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from credit_risk.monitoring.input_checks import InputDriftError
from credit_risk.serving.rawio import ContractError
from credit_risk.serving.schemas import ScoreRequest, ScoreResponse

app = FastAPI(title="Credit Risk Scoring API", version="1.0.0")


def serving_dir() -> str:
    return os.getenv("SERVING_DIR", "serving_model")


@lru_cache(maxsize=1)
def _load(path: str):
    from credit_risk.serving.scorer import Scorer

    return Scorer(path)


def get_scorer():
    try:
        return _load(serving_dir())
    except Exception as exc:  # noqa: BLE001 - cualquier fallo de carga es "no disponible"
        raise HTTPException(503, f"Modelo no disponible en {serving_dir()}: {exc}") from exc


def _model_info(meta: dict) -> dict:
    r = meta["registry"]
    return {
        "name": r["name"],
        "alias": r["alias"],
        "version": r["version"],
        "run_name": meta["run_name"],
        "run_id": r["run_id"],
    }


@app.get("/health")
def health() -> dict:
    s = get_scorer()
    return {"status": "ok", "model": _model_info(s.meta), "schema_sha256": s.meta["schema_sha256"]}


@app.get("/contract")
def contract() -> dict:
    """Qué espera la API: tablas y columnas del contrato, variables obligatorias y cortes."""
    s = get_scorer()
    prof = s.meta["input_check"]["null_profile"]
    p_max = s.meta["input_check"]["cfg"]["full_null_p"]
    return {
        "tables": {t: sorted(cols) for t, cols in s.schema.items() if t != "base"},
        "required_features": sorted(f for f, v in prof.items() if v["ref"] < p_max),
        "cutoffs": s.meta["cutoffs"],
        "score": s.meta["score"],
        "leakage_mode": s.meta["leakage_mode"],
    }


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    s = get_scorer()
    try:
        r = s.score(req.case_id, req.date_decision, req.tables)
    except ContractError as exc:
        raise HTTPException(422, {"type": "contract", "errors": exc.errors}) from exc
    except InputDriftError as exc:
        detail = {"type": "input_out_of_profile", "violations": exc.violations}
        raise HTTPException(422, detail) from exc
    c = s.meta["cutoffs"]
    return ScoreResponse(
        case_id=r.case_id,
        pd=r.pd,
        score=r.score,
        decision=r.decision,
        reasons=r.reasons,
        model=_model_info(s.meta),
        cutoffs={"approve_max_pd": c["approve_max_pd"], "decline_min_pd": c["decline_min_pd"]},
        timings_ms=r.timings_ms,
    )
