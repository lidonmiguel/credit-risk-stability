"""API de scoring. Carga el modelo *champion* del registro de MLflow.

Arranque:  uvicorn credit_risk.serving.api:app --port 8000
"""

from __future__ import annotations

import os

import pandas as pd
from fastapi import FastAPI, HTTPException

from credit_risk.models.calibration import pd_to_score
from credit_risk.serving.schemas import ScoreRequest, ScoreResponse

MODEL_URI = os.getenv("MODEL_URI", "models:/credit-risk-pd@champion")
APPROVE_BELOW = float(os.getenv("APPROVE_BELOW", "0.03"))
DECLINE_ABOVE = float(os.getenv("DECLINE_ABOVE", "0.10"))

app = FastAPI(title="Credit Risk Scoring API", version="0.1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        import mlflow

        _model = mlflow.pyfunc.load_model(MODEL_URI)
    return _model


def decide(pd_: float) -> str:
    if pd_ < APPROVE_BELOW:
        return "APPROVE"
    if pd_ > DECLINE_ABOVE:
        return "DECLINE"
    return "REVIEW"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    try:
        model = get_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Modelo no disponible: {exc}") from exc

    X = pd.DataFrame([req.features])
    pd_ = float(model.predict(X)[0])
    return ScoreResponse(
        case_id=req.case_id,
        pd=pd_,
        score=float(pd_to_score([pd_])[0]),
        decision=decide(pd_),
        reasons=[],  # TODO: integrar explain.reason_codes con el modelo cargado
        model_version=MODEL_URI,
    )
