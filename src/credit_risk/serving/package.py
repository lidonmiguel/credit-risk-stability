"""Paquete de servicio: el modelo de un alias del registro + su contrato, autocontenido.

``export_serving(cfg, alias, out)`` resuelve ``models:/<registered_model>@<alias>`` a una
versión concreta y escribe en ``out``:

- ``model/``: el modelo MLflow (pyfunc) descargado del registro, tal cual;
- ``config.json``: la configuración con el modo de fechas del run (cómo se construyen sus
  variables);
- ``schema.json``: el contrato de las tablas crudas (``artifacts/schema.json``);
- ``serving.json``:
  - registro: nombre, alias, versión, run;
  - cortes de decisión (``strategy``, fijados en la ventana de calibración);
  - parámetros del score, nº de reason codes, texto de cada variable y redacción de la carta;
  - perfil de nulos de entrada (``monitoring.input_checks``).

Por qué un paquete y no el registro en caliente: el contenedor no depende de la base de datos
de MLflow ni de rutas absolutas de la máquina que entrenó. La trazabilidad no se pierde: la
versión y el run quedan en ``serving.json`` y los expone ``/health``. Promover otra versión =
mover el alias en el registro y volver a exportar.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from credit_risk.config import Config

SERVING_VERSION = 1


def reason_texts(cfg: Config, features: list[str]) -> dict[str, str]:
    """Texto legible de cada variable (diccionario oficial). Sin diccionario, el nombre."""
    from credit_risk.data.records import logical_tables
    from credit_risk.explain.describe import FeatureDictionary, load_definitions

    d = cfg.data
    path = Path(d.definitions_path) if d.definitions_path else None
    if path is None or not path.exists():
        return {f: f for f in features}
    names = FeatureDictionary(
        load_definitions(path, d.definition_swaps),
        [*d.static_tables, *logical_tables(d.depth_tables, d.record_splits)],
    )
    return {f: names.text(f) for f in features}


def serving_contract(cfg: Config, run_name: str) -> tuple[Config, dict]:
    """Contrato de servicio del run: cortes, score, reason codes y perfil de entrada."""
    from credit_risk.evaluation.strategy import fit_cutoffs
    from credit_risk.models.portable import run_input_check
    from credit_risk.models.train import load_run

    bundle, preds = load_run(cfg, run_name)
    features = list(bundle["features"])
    mode, input_check = run_input_check(cfg, run_name, features)
    cfg = cfg.model_copy(update={"leakage": cfg.leakage.model_copy(update={"mode": mode})})
    st = cfg.strategy
    cal = preds.loc[preds["sample"] == "calibration", "pd"]
    cut = fit_cutoffs(cal.to_numpy(), st.approval_rate, st.review_rate)
    return cfg, {
        "version": SERVING_VERSION,
        "run_name": run_name,
        "leakage_mode": mode,
        "features": features,
        "feature_list_sha256": bundle.get("feature_list_sha256"),
        "cutoffs": {
            "approve_max_pd": cut.approve_max_pd,
            "decline_min_pd": cut.decline_min_pd,
            "fitted_on": f"calibración ({len(cal):,} casos), aprobación "
            f"{st.approval_rate:.0%} y revisión {st.review_rate:.0%}",
        },
        "score": {"base_score": st.base_score, "base_odds": st.base_odds, "pdo": st.pdo},
        "reason_codes": cfg.explain.reason_codes,
        "reason_text": reason_texts(cfg, features),
        "reason_wording": dict(cfg.explain.reason_wording),
        "input_check": input_check,
    }


def export_serving(cfg: Config, alias: str, out_dir: str | Path) -> Path:
    """Exporta el modelo del alias y su contrato a ``out_dir`` (se reemplaza si existe)."""
    import mlflow
    from mlflow import MlflowClient

    t = cfg.tracking
    mlflow.set_tracking_uri(t.mlflow_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(t.registered_model, alias)
    run_name = mv.tags.get("run_name") or client.get_run(mv.run_id).info.run_name
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{t.registered_model}/{mv.version}", dst_path=str(out / "model")
    )
    cfg, contract = serving_contract(cfg, run_name)
    contract["registry"] = {
        "name": t.registered_model,
        "alias": alias,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "uri": f"models:/{t.registered_model}/{mv.version}",
    }
    schema = Path(cfg.paths.schema_path).read_text(encoding="utf-8")
    contract["schema_sha256"] = hashlib.sha256(schema.encode()).hexdigest()
    (out / "schema.json").write_text(schema, encoding="utf-8")
    (out / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    (out / "serving.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out
