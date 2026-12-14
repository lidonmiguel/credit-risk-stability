"""Registro de modelos en MLflow con alias y regla de promoción (ADR-010).

- **Un modelo registrado** (``tracking.registered_model``, ``credit-risk-pd``); cada run
  entrenado es una versión. El **alias** dice su papel: ``champion``, ``challenger_*`` o
  ``previous_champion`` (para revertir).
- La versión empaqueta el bundle completo (modelo, calibrador, lista de variables y su
  SHA-256) como ``pyfunc``. ``predict`` devuelve la **PD calibrada**, que es lo que consume la
  API (``models:/credit-risk-pd@champion``).
- ``promotion_check`` aplica la regla escrita de ADR-010. **Un challenger que no pasa las
  puertas de gobierno no se promueve por mucho que gane en métrica.**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config

# Diferencia mínima de estabilidad OOT para promover: el mismo umbral que la ablación (ADR-005),
# del orden de la sd del Gini medio entre folds.
MIN_STABILITY_GAIN = 0.005
MAX_OOF_STABILITY_LOSS = 0.005
MAX_ECE_INCREASE = 0.001
MIN_AIR = 0.80


@dataclass
class Candidate:
    """Lo que la regla necesita saber de un modelo (de su JSON de métricas y sus tags)."""

    run_name: str
    oot_stability: float
    oof_stability: float
    oot_ece: float
    monotone_violations: int = 0
    protected_features: list[str] = field(default_factory=list)
    leakage_suspects: int = 0
    min_air: float = 1.0
    compliance: str = "approved"  # approved | pending | rejected
    weeks_in_shadow: int = 0
    shadow_alerts: int = 0


def promotion_check(champion: Candidate, challenger: Candidate) -> tuple[bool, list[str]]:
    """Regla de ADR-010. Devuelve (promovible, motivos de bloqueo).

    Orden: primero las **puertas de gobierno** (no negociables), después las de **evidencia**
    (ventaja material y sin degradar calibración), y por último las **operativas** (sombra).
    """
    reasons = []
    # 1) gobierno
    if challenger.protected_features:
        reasons.append(f"atributos protegidos como variable: {challenger.protected_features}")
    if challenger.leakage_suspects:
        reasons.append(f"{challenger.leakage_suspects} variables sospechosas de fuga (ADR-008)")
    if challenger.monotone_violations:
        reasons.append(f"{challenger.monotone_violations} restricciones de monotonía violadas")
    if challenger.compliance != "approved":
        reasons.append(f"cumplimiento normativo: {challenger.compliance}")
    if challenger.min_air < min(MIN_AIR, champion.min_air):
        reasons.append(
            f"AIR mínimo {challenger.min_air:.2f} < {min(MIN_AIR, champion.min_air):.2f}"
        )
    # 2) evidencia
    gain = challenger.oot_stability - champion.oot_stability
    if gain < MIN_STABILITY_GAIN:
        reasons.append(f"ganancia de estabilidad OOT {gain:+.4f} < {MIN_STABILITY_GAIN}")
    if champion.oof_stability - challenger.oof_stability > MAX_OOF_STABILITY_LOSS:
        reasons.append("empeora la estabilidad en los folds")
    if challenger.oot_ece - champion.oot_ece > MAX_ECE_INCREASE:
        reasons.append(f"ECE OOT {challenger.oot_ece:.4f} peor que {champion.oot_ece:.4f}")
    # 3) operativa: al menos 4 informes semanales en sombra sin ALERT propia
    if challenger.weeks_in_shadow < 4:
        reasons.append(f"{challenger.weeks_in_shadow} semanas en sombra (< 4)")
    if challenger.shadow_alerts:
        reasons.append(f"{challenger.shadow_alerts} semanas en ALERT durante la sombra")
    return not reasons, reasons


# --------------------------------------------------------------------------- MLflow
def model_frame(bundle: dict, df) -> pd.DataFrame:
    """Matriz del modelo: variables en su orden; texto → número (nulo si no lo es).

    La usan el ``predict`` del pyfunc y los reason codes de la API (SHAP sobre la misma
    matriz que da la PD).
    """
    x = pd.DataFrame(df).reindex(columns=bundle["features"])
    for c in x.select_dtypes(include="object").columns:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x


def _pyfunc_class():
    import mlflow

    class PDModel(mlflow.pyfunc.PythonModel):
        """Bundle de ``train.save_run`` → PD calibrada."""

        def load_context(self, context):
            import joblib

            self.bundle = joblib.load(context.artifacts["bundle"])

        def predict(self, context, model_input, params=None):
            from credit_risk.models.registry import model_frame

            b = self.bundle
            x = model_frame(b, model_input)
            model = b["model"]
            raw = model.predict_proba(x)
            raw = raw[:, 1] if np.ndim(raw) == 2 else raw
            return b["calibrator"].transform(raw)

    return PDModel


def register_run(
    cfg: Config,
    run_name: str,
    alias: str,
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> str:
    """Registra el bundle de ``models/<run_name>`` y le asigna ``alias``.

    Usa el último run de MLflow con ese nombre (el que generó el bundle). Si el alias ya
    apunta a una versión de ese mismo run, no crea otra (idempotente). Devuelve la versión.
    """
    import mlflow
    from mlflow import MlflowClient

    t = cfg.tracking
    mlflow.set_tracking_uri(t.mlflow_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(t.experiment)
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise LookupError(f"No hay run de MLflow llamado {run_name}")
    run_id = runs[0].info.run_id
    bundle_path = Path(cfg.paths.models) / run_name / "model.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Falta {bundle_path}: reentrena con `credit-risk train`")

    try:
        current = client.get_model_version_by_alias(t.registered_model, alias)
        if current.run_id == run_id:
            return current.version
    except Exception:  # noqa: BLE001 - el alias aún no existe
        pass

    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=_pyfunc_class()(),
            artifacts={"bundle": str(bundle_path)},
        )
    mv = mlflow.register_model(info.model_uri, t.registered_model, tags={"run_name": run_name})
    client.set_registered_model_alias(t.registered_model, alias, mv.version)
    for k, v in {"role": alias, **(tags or {})}.items():
        client.set_model_version_tag(t.registered_model, mv.version, k, str(v))
    if description:
        client.update_model_version(t.registered_model, mv.version, description=description)
    return mv.version
