"""Contratos de entrada/salida de la API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    case_id: int
    features: dict[str, float | str | None] = Field(
        ...,
        description="Variables ya agregadas a nivel solicitud (mismo esquema que el entrenamiento)",
    )


class ScoreResponse(BaseModel):
    case_id: int
    pd: float = Field(..., ge=0, le=1, description="Probabilidad de impago calibrada")
    score: float = Field(..., description="Puntuación (base 600, PDO 20)")
    decision: str = Field(..., description="APPROVE | REVIEW | DECLINE")
    reasons: list[str] = Field(default_factory=list, description="Principales motivos de riesgo")
    model_version: str
