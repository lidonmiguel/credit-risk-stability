"""Puntuación de una solicitud con un paquete de servicio (``serving.package``).

Flujo de ``Scorer.score``:

1. **Contrato:** los registros crudos se validan contra ``schema.json`` (``rawio``).
2. **Variables:** se escriben como un split ``test`` de un caso y se construyen con
   ``cli.build_features``, el mismo código que en entrenamiento y Kaggle.
3. **Control de entrada:** perfil de nulos del modelo. Con un caso solo aplica la regla del
   100 %: una variable que en el OOT nunca falta (p. ej. la anualidad o la edad) tiene que
   venir. Si no, ``InputDriftError``: no se puntúa en silencio.
4. **PD:** el ``predict`` del pyfunc del registro (PD calibrada), sin reimplementarlo.
5. **Score** (``pd_to_score``), **decisión** (cortes del paquete) y **reason codes**: SHAP del
   booster (log-odds), solo contribuciones que suben el riesgo, y redacción de la carta con
   ``letter_reasons`` (carta = registro interno, ADR-009).
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.config import Config
from credit_risk.data.load import Schema, load_schema
from credit_risk.evaluation.strategy import Cutoffs
from credit_risk.explain.reason_codes import (
    letter_reasons,
    reason_record,
    shap_contributions,
    top_reasons,
)
from credit_risk.models.calibration import pd_to_score
from credit_risk.models.registry import model_frame
from credit_risk.monitoring.input_checks import NullCheckCfg, assert_null_rates
from credit_risk.serving.rawio import base_frame, validate_tables, write_split


@dataclass
class Scored:
    case_id: int
    pd: float
    score: float
    decision: str
    reasons: list[dict[str, Any]]
    timings_ms: dict[str, float]


class Scorer:
    def __init__(self, package_dir: str | Path):
        import mlflow

        root = Path(package_dir)
        self.root = root
        self.meta: dict = json.loads((root / "serving.json").read_text(encoding="utf-8"))
        self.cfg = Config.model_validate_json((root / "config.json").read_text(encoding="utf-8"))
        self.schema: Schema = load_schema(root / "schema.json")
        self.pyfunc = mlflow.pyfunc.load_model(str(root / "model"))
        self.bundle = self.pyfunc.unwrap_python_model().bundle
        self.features: list[str] = self.meta["features"]
        if list(self.bundle["features"]) != self.features:
            raise ValueError("El modelo del paquete no corresponde a su contrato")
        c = self.meta["cutoffs"]
        self.cutoffs = Cutoffs(c["approve_max_pd"], c["decline_min_pd"])
        ic = self.meta["input_check"]
        self._check = (ic["null_profile"], NullCheckCfg(**ic["cfg"]))
        # redirect_stdout es global al proceso y FastAPI atiende en un pool de hilos
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ variables
    def features_for(
        self, case_id: int, date_decision: date, tables: dict[str, list[dict[str, Any]]]
    ) -> pd.DataFrame:
        """Registros crudos validados → fila de variables del modelo (mismo pipeline)."""
        from credit_risk.cli import build_features
        from credit_risk.models.train import load_feature_frame

        frames = validate_tables(case_id, tables, self.schema, self.cfg.data.id_col)
        base = base_frame(case_id, date_decision, self.schema)
        with tempfile.TemporaryDirectory(prefix="crs-") as tmp:
            write_split(Path(tmp) / "raw", "test", base, frames, self.schema)
            paths = self.cfg.paths.model_copy(
                update={
                    "raw": Path(tmp) / "raw",
                    "processed": Path(tmp) / "processed",
                    "schema_path": self.root / "schema.json",
                }
            )
            cfg = self.cfg.model_copy(update={"paths": paths})
            with self._lock, contextlib.redirect_stdout(io.StringIO()):  # informa por lotes
                build_features(cfg, ["test"], batches=1)
            x = load_feature_frame(cfg, self.features, "test")
        return x.set_index(self.cfg.data.id_col).reindex(columns=self.features)

    # ------------------------------------------------------------------ puntuación
    def score_features(self, x: pd.DataFrame) -> list[Scored]:
        """Variables ya construidas → PD, score, decisión y motivos (una fila por caso)."""
        t0 = time.perf_counter()
        assert_null_rates(x, *self._check)  # fail-loud
        pd_ = np.asarray(self.pyfunc.predict(x.reset_index(drop=True)), dtype=float)
        sc = self.meta["score"]
        score = pd_to_score(pd_, sc["base_score"], sc["base_odds"], sc["pdo"])
        decision = self.cutoffs.decide(pd_)
        xm = model_frame(self.bundle, x)
        contrib, _ = shap_contributions(self.bundle["model"], xm)
        text = self.meta["reason_text"]
        reasons = top_reasons(contrib, self.meta["reason_codes"], text=lambda f: text.get(f, f))
        record = reason_record(reasons)
        letter = letter_reasons(record, self.meta["reason_wording"])
        letter["shap"] = record["shap"].to_numpy()
        ms = (time.perf_counter() - t0) * 1000
        out = []
        for i, case in enumerate(x.index):
            rows = letter[letter["case"] == case]
            out.append(
                Scored(
                    case_id=int(case),
                    pd=float(pd_[i]),
                    score=float(score[i]),
                    decision=str(decision[i]),
                    reasons=[
                        {
                            "rank": int(r.rank),
                            "feature": r.feature,
                            "text": r.text,
                            "shap": round(float(r.shap), 6),
                        }  # fmt: skip
                        for r in rows.itertuples()
                    ],
                    timings_ms={"model": round(ms, 1)},
                )
            )
        return out

    def score(
        self, case_id: int, date_decision: date, tables: dict[str, list[dict[str, Any]]]
    ) -> Scored:
        t0 = time.perf_counter()
        x = self.features_for(case_id, date_decision, tables)
        t1 = time.perf_counter()
        res = self.score_features(x)[0]
        res.timings_ms["features"] = round((t1 - t0) * 1000, 1)
        return res
