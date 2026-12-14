"""Contratos de entrada y salida de la API.

La entrada son los **registros crudos** de la solicitud, por tabla, con los nombres y tipos
de ``artifacts/schema.json``. Las variables se calculan en el servidor con el pipeline de
entrenamiento (``serving.scorer``). Fechas en ISO (``YYYY-MM-DD``).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: int = Field(..., ge=0)
    date_decision: date
    tables: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description="Registros crudos por tabla (static_0, person_1, credit_bureau_a_1…); "
        "una tabla ausente = la fuente no tiene registros del caso",
    )


class Reason(BaseModel):
    rank: int
    feature: str = Field(..., description="Variable del modelo (registro interno)")
    text: str = Field(..., description="Redacción de la carta: la misma variable, sin ocultar")
    shap: float = Field(..., gt=0, description="Contribución al riesgo (log-odds)")


class ModelInfo(BaseModel):
    name: str
    alias: str
    version: str
    run_name: str
    run_id: str


class Cutoffs(BaseModel):
    approve_max_pd: float
    decline_min_pd: float


class ScoreResponse(BaseModel):
    case_id: int
    pd: float = Field(..., ge=0, le=1, description="Probabilidad de impago calibrada")
    score: float = Field(..., description="Puntos (base 600 a odds 50:1, PDO 20)")
    decision: Literal["aprobar", "revisar", "denegar"]
    reasons: list[Reason] = Field(
        default_factory=list,
        description="Hasta k motivos que suben el riesgo; carta = registro interno (ADR-009)",
    )
    model: ModelInfo
    cutoffs: Cutoffs
    timings_ms: dict[str, float]
