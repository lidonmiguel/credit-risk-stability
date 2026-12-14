"""Punto de entrada: ``credit-risk {download,schema,features,select-features,train,...}``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_download(args: argparse.Namespace) -> None:
    from credit_risk.data.download import DownloadError, check, download, from_zip

    try:
        if args.from_zip:
            from_zip(args.from_zip, args.dest, force=args.force, include_csv=args.include_csv)
        elif args.check:
            check(args.dest)
        else:
            download(
                args.dest, force=args.force, include_csv=args.include_csv, keep_zip=args.keep_zip
            )
    except DownloadError as exc:
        sys.exit(f"[error] {exc}")


def _all_tables(cfg) -> list[str]:
    return ["base", *cfg.data.static_tables, *cfg.data.depth_tables]


def _scan_split(cfg, split: str, schema, tables: list[str]):
    """LazyFrames conformados al contrato; las tablas ausentes en el split se omiten.

    Las tablas con ``data.record_splits`` se devuelven ya separadas en sus tablas lógicas.
    """
    from credit_risk.data.load import scan_table
    from credit_risk.data.records import expand_tables

    out = {}
    for t in tables:
        try:
            out[t] = scan_table(cfg.paths.raw, split, t, schema[t])
        except FileNotFoundError:
            print(f"[aviso] tabla {t} no encontrada en {split}, se omite")
    return expand_tables(out, cfg.data.record_splits)


def _schema(cfg, rebuild: bool = False):
    """Contrato de esquema: se lee de ``paths.schema_path`` o se infiere de train y se guarda.

    Incluye las columnas con flag de centinela, decididas en train y congeladas.
    """
    from credit_risk.data.leakage import sentinel_flag_columns
    from credit_risk.data.load import build_schema, load_schema, save_schema
    from credit_risk.data.records import validate_record_splits

    path = Path(cfg.paths.schema_path)
    if path.is_file() and not rebuild:
        schema = load_schema(path)
        validate_record_splits(cfg.data.record_splits, schema)
        return schema
    schema = build_schema(cfg.paths.raw, _all_tables(cfg))
    validate_record_splits(cfg.data.record_splits, schema)
    tables = _scan_split(cfg, "train", schema, [*cfg.data.static_tables, *cfg.data.depth_tables])
    flags = sentinel_flag_columns(tables, cfg.leakage)
    save_schema(schema, path, sentinel_flags=flags)
    n_cols = sum(len(c) for c in schema.values())
    n_flags = sum(len(c) for c in flags.values())
    print(
        f"Esquema inferido de train: {len(schema)} tablas, {n_cols} columnas, "
        f"{n_flags} flags de centinela -> {path}"
    )
    return schema


def cmd_schema(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config

    _schema(load_config(args.config), rebuild=True)


def cmd_features(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    build_features(cfg, args.split or ["train", "test"], args.batches)


def build_features(cfg, splits=("train", "test"), batches: int | None = None) -> None:
    """Dataset de features por lotes de case_id para cada split (también lo usa Kaggle)."""
    import shutil
    import time

    import polars as pl

    from credit_risk.data.aggregate import build_case_table
    from credit_risk.data.leakage import apply_policies, validate_policy
    from credit_risk.data.load import load_sentinel_flags, scan_base, scan_table
    from credit_risk.data.records import physical_name, split_schema
    from credit_risk.models.train import features_path

    d, f = cfg.data, cfg.features
    schema = _schema(cfg)
    validate_policy(cfg.leakage, split_schema(schema, d.record_splits))
    flags = load_sentinel_flags(cfg.paths.schema_path)
    n_batches = batches or f.case_batches
    for split in splits:
        base_all = scan_base(cfg.paths.raw, split, schema["base"])
        static_all = _scan_split(cfg, split, schema, d.static_tables)
        depth_all = _scan_split(cfg, split, schema, d.depth_tables)
        # case_id presentes en la tabla FÍSICA de cada tabla lógica, antes de la política:
        # distinguen "la fuente no tiene al caso" (recuento nulo) de "subconjunto vacío" (0)
        physical = {t: physical_name(t, d.record_splits) for t in depth_all}
        raw_ids = {
            p: scan_table(cfg.paths.raw, split, p, schema[p]).select(d.id_col)
            for p in dict.fromkeys(physical.values())
        }
        out = features_path(cfg, split)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        # Lotes de case_id: la política y los agregados de un caso solo dependen de sus filas,
        # así que cada lote es independiente y la memoria queda acotada a 1/n de los casos
        for k in range(n_batches):
            t0 = time.perf_counter()
            in_batch = pl.col(d.id_col) % n_batches == k
            base = base_all.filter(in_batch)
            static = {t: lf.filter(in_batch) for t, lf in static_all.items()}
            depth = {t: lf.filter(in_batch) for t, lf in depth_all.items()}
            clean = apply_policies(
                {**static, **depth}, base, cfg.leakage, flags, d.id_col, d.date_col
            )
            build_case_table(
                base,
                {t: clean[t] for t in depth},
                d.id_col,
                static_tables={t: clean[t] for t in static},
                two_level=f.two_level,
                missing_codes=d.missing_codes,
                source_ids={t: raw_ids[p].filter(in_batch) for t, p in physical.items()},
            ).sink_parquet(out / f"part-{k:03d}.parquet")
            print(f"{split} lote {k + 1}/{n_batches}: {time.perf_counter() - t0:.0f} s")
        print(f"{split}: features ({cfg.leakage.mode}) guardadas en {out}/")


def _dev_dataset(cfg):
    """Dataset de features de train (``features_path``) y última semana de desarrollo."""
    import polars as pl

    from credit_risk.models.train import features_path

    path = features_path(cfg, "train")
    if not path.is_dir():
        sys.exit(f"[error] falta {path}: ejecuta antes `credit-risk features`")
    lf = pl.scan_parquet(path / "*.parquet")
    last_dev = lf.select(pl.col(cfg.data.week_col).max()).collect().item() - cfg.split.holdout_weeks
    return lf, last_dev


def _extraction_lag(cfg, schema):
    """Desfase semanal de extracción (meses de la tabla de desfase posteriores a la decisión)."""
    import polars as pl

    from credit_risk.data.load import scan_base
    from credit_risk.data.profile import ym_months_after_by_week
    from credit_risk.data.records import scan_tables

    st = cfg.features.stability
    if st.lag_table is None or st.lag_year_month is None:
        return None
    raw = scan_tables(cfg.paths.raw, "train", [st.lag_table], schema, cfg.data.record_splits)
    base = scan_base(cfg.paths.raw, "train", schema["base"])
    lag = ym_months_after_by_week(raw[st.lag_table], base, *st.lag_year_month, bucket_weeks=1)
    return lag.select(pl.col("week_from").alias("week"), pl.col("mean_months_after").alias("lag"))


def cmd_stability(args: argparse.Namespace) -> None:
    """Tabla de estabilidad de las variables AGREGADAS (depth 1/2) sobre el desarrollo."""
    import time

    import polars as pl

    from credit_risk.config import load_config
    from credit_risk.data.records import logical_tables
    from credit_risk.monitoring.report import (
        StabilityWeeks,
        feature_sources,
        lag_design,
        stability_report,
    )

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    d, f = cfg.data, cfg.features
    lf, last_dev = _dev_dataset(cfg)
    schema = lf.collect_schema()
    numeric = [c for c, t in schema.items() if t.is_numeric() or t == pl.Boolean]
    sources = feature_sources(numeric, logical_tables(d.depth_tables, d.record_splits))
    weeks = StabilityWeeks.from_last_dev(last_dev, f.stability.reference_weeks)
    lag = _extraction_lag(cfg, _schema(cfg))
    design = lag_design(lag, weeks.dev) if lag is not None else None
    dev = lf.filter(pl.col(d.week_col) <= last_dev)

    def read(cols: list[str]) -> pl.DataFrame:
        return dev.select(d.week_col, d.target_col, *cols).collect(engine="streaming")

    t0 = time.perf_counter()
    table = stability_report(
        read,
        sources,
        weeks,
        f.stability,
        f.selection,
        d.week_col,
        d.target_col,
        cfg.monitoring.psi_bins,
        design,
        batch_size=args.batch_size,
        seed=cfg.seed,
        progress=lambda m: print(f"  {m} ({time.perf_counter() - t0:.0f} s)"),
    )
    out = Path(f.stability_report_agg)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out)
    counts = dict(table.group_by("flag").len().iter_rows())
    print(f"{out}: {table.height} variables agregadas {counts}")


def _stability_reports(cfg):
    """Informes de estabilidad de estáticas y agregadas, unidos, y su procedencia."""
    import polars as pl

    from credit_risk.features.build import file_sha256
    from credit_risk.monitoring.report import read_stability_report

    paths = [Path(cfg.features.stability_report), Path(cfg.features.stability_report_agg)]
    present = [p for p in paths if p.is_file()]
    if not present:
        sys.exit(
            "[error] no hay informes de estabilidad: 02_temporal_drift y `credit-risk stability`"
        )
    table = pl.concat([read_stability_report(p) for p in present], how="diagonal_relaxed")
    dupes = table.filter(pl.col("feature").is_duplicated())["feature"].unique().to_list()
    if dupes:
        raise ValueError(f"variables en más de un informe de estabilidad: {dupes[:10]}")
    provenance = {
        "stability_reports": {p.as_posix(): file_sha256(p) for p in present},
    }
    return table, provenance


def _monotone(cfg, lf, sel, last_dev: int) -> tuple[dict[str, int], list[dict]]:
    """Restricciones de monotonía con las semanas del modelo final (ADR-007), en submuestra."""
    from dataclasses import asdict

    import polars as pl

    from credit_risk.features.monotone import derive_monotone
    from credit_risk.models.train import final_train_weeks

    d, m = cfg.data, cfg.features.monotone
    lo, hi = final_train_weeks(cfg, sel.train_from_week, last_dev)
    win = lf.filter(pl.col(d.week_col).is_between(lo, hi))
    n = win.select(pl.len()).collect().item()
    df = (
        win.select(d.week_col, d.target_col, *sel.features)
        .gather_every(max(1, n // m.sample))
        .collect(engine="streaming")
        .to_pandas()
    )
    constraints, evidence = derive_monotone(
        df, sel.features, d.target_col, d.week_col, m.max_bins, m.min_bin_share, m.min_rho,
        m.n_blocks,
    )  # fmt: skip
    print(f"monotonía (semanas {lo}–{hi}, {len(df):,} casos): {len(constraints)} restringidas")
    return constraints, [asdict(e) for e in evidence]


def cmd_select_features(args: argparse.Namespace) -> None:
    import polars as pl

    from credit_risk.config import load_config
    from credit_risk.features.build import (
        MODEL_TYPES,
        feature_list_path,
        select_stable_features,
        write_feature_list,
    )

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    stability, provenance = _stability_reports(cfg)
    lf, last_dev = _dev_dataset(cfg)
    # R5 lee del dataset solo las supervivientes de R1–R4, en una submuestra (build.py)
    dev = lf.filter(pl.col(cfg.data.week_col) <= last_dev)
    for model_type in args.model_type or MODEL_TYPES:
        sel = select_stable_features(
            stability,
            dev,
            model_type,
            cfg.features.selection,
            cfg.features.stability,
            cfg.split,
            last_dev,
            cfg.leakage.mode,
            cfg.seed,
        )
        if model_type == "gbdt":
            sel.monotone, sel.monotone_evidence = _monotone(cfg, lf, sel, last_dev)
        out = write_feature_list(
            sel, feature_list_path(cfg.paths.artifacts, cfg.leakage.mode, model_type), provenance
        )
        counts = {a: len(sel.by_action(a)) for a in ("keep", "drop")}
        print(f"{model_type}: {counts}, train_from_week={sel.train_from_week} -> {out}")


def cmd_train(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config
    from credit_risk.models.train import train

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    train(
        cfg,
        args.model,
        exclude=tuple(args.exclude or ()),
        train_from_week=args.train_from_week,
        run_name=args.run_name,
        feature_list=args.feature_list,
    )


def cmd_tune(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config
    from credit_risk.models.tune import tune, write_tuned_config, write_tuning_report

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    res = tune(cfg, args.model, args.trials)
    name = f"tuning_{res['model']}_{cfg.leakage.mode}.json"
    rep = write_tuning_report(res, Path(cfg.paths.reports) / "metrics" / name)
    out = write_tuned_config(res, args.model, args.out)
    print(f"mejor trial {res['best_trial']}: oof_stability {res['best_value']:.4f} -> {out}, {rep}")


def cmd_ablate(args: argparse.Namespace) -> None:
    import json

    from credit_risk.config import load_config
    from credit_risk.models.ablation import ablate

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    res = ablate(cfg, args.model, args.protocol, args.only or [])
    out = Path(cfg.paths.reports) / "metrics" / f"ablation_{res['model']}_{cfg.leakage.mode}.json"
    text = json.dumps(res, indent=2, ensure_ascii=False, default=float)
    out.write_text(text + "\n", encoding="utf-8")
    for r in res["blocks"]:
        print(f"{r['block']:<24} coste {r['cost']:+.4f}  {r['decision']}")
    print(f"-> {out}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Informe semanal completo (drift + Gini + O/E global, por sexo y edad + recalibración)."""
    from credit_risk.config import load_config
    from credit_risk.monitoring.pipeline import run_evaluate

    for path in run_evaluate(load_config(args.config), args.run):
        print(f"-> {path}")


def cmd_drift(args: argparse.Namespace) -> None:
    """Solo drift (PSI del score y CSI top-N): no necesita el impago observado."""
    from credit_risk.config import load_config
    from credit_risk.monitoring.pipeline import run_drift

    for path in run_drift(load_config(args.config), args.run):
        print(f"-> {path}")


def cmd_register(args: argparse.Namespace) -> None:
    """Registra en MLflow los modelos de ``configs/registry.yaml`` con su alias (ADR-010)."""
    import yaml

    from credit_risk.config import load_config
    from credit_risk.models.registry import register_run

    cfg = load_config(args.config)
    entries = yaml.safe_load(Path(args.registry).read_text(encoding="utf-8"))["models"]
    for e in entries:
        if args.only and e["run"] not in args.only:
            continue
        v = register_run(cfg, e["run"], e["alias"], e.get("tags"), e.get("description"))
        print(f"{cfg.tracking.registered_model} v{v} @{e['alias']} <- {e['run']}")


def cmd_export_serving(args: argparse.Namespace) -> None:
    """Paquete de servicio de la API: modelo del alias del registro + contrato (semana 6)."""
    from credit_risk.config import load_config
    from credit_risk.serving.package import export_serving

    cfg = load_config(args.config)
    out = export_serving(cfg, args.alias, args.out)
    meta = __import__("json").loads((out / "serving.json").read_text(encoding="utf-8"))
    r, c = meta["registry"], meta["cutoffs"]
    print(
        f"{r['name']} v{r['version']} @{r['alias']} ({meta['run_name']}) -> {out}/\n"
        f"cortes: aprobar PD ≤ {c['approve_max_pd']:.4f}; denegar PD > {c['decline_min_pd']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in {
        "download": cmd_download,
        "schema": cmd_schema,
        "features": cmd_features,
        "stability": cmd_stability,
        "select-features": cmd_select_features,
        "train": cmd_train,
        "tune": cmd_tune,
        "ablate": cmd_ablate,
        "evaluate": cmd_evaluate,
        "drift": cmd_drift,
        "register": cmd_register,
        "export-serving": cmd_export_serving,
    }.items():
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        if name in ("train", "tune", "ablate"):
            p.add_argument("--model", default="configs/model_lgbm.yaml")
        if name == "register":
            p.add_argument("--registry", default="configs/registry.yaml")
            p.add_argument("--only", action="append", help="solo estos runs (repetible)")
        if name in ("evaluate", "drift"):
            p.add_argument("--run", default="lgbm_champion_strict", help="run en models/")
        if name == "train":
            p.add_argument("--exclude", action="append", help="patrón fnmatch (repetible)")
            p.add_argument("--train-from-week", type=int, help="sobrescribe el del artefacto")
            p.add_argument("--run-name", help="nombre del run y del JSON de métricas")
            p.add_argument("--feature-list", help="otro artefacto de features (p. ej. el strict)")
        if name == "export-serving":
            p.add_argument("--alias", default="champion")
            p.add_argument("--out", default="serving_model", help="directorio del paquete")
        if name == "tune":
            p.add_argument("--trials", type=int, help="≤ 50; por defecto, tuning.n_trials")
            p.add_argument("--out", default="configs/model_lgbm_tuned.yaml")
        if name == "ablate":
            p.add_argument("--protocol", default="configs/ablation.yaml")
            p.add_argument("--only", action="append", help="solo estos bloques (repetible)")
        if name == "select-features":
            p.add_argument(
                "--model-type",
                action="append",
                choices=["scorecard", "gbdt"],
                help="repetible; por defecto, todos",
            )
        if name == "features":
            p.add_argument("--batches", type=int, help="lotes de case_id (features.case_batches)")
            p.add_argument(
                "--split", action="append", choices=["train", "test"], help="por defecto, ambos"
            )
        if name == "stability":
            p.add_argument("--batch-size", type=int, default=60, help="variables por lote")
        if name in ("features", "stability", "select-features", "train", "tune", "ablate"):
            p.add_argument(
                "--leakage-mode",
                choices=["strict", "competition"],
                help="sobrescribe leakage.mode de la config (champion = strict)",
            )
        if name == "download":
            p.add_argument("--dest", default="data/raw", help="directorio de destino")
            p.add_argument("--force", action="store_true", help="descarga y extrae de nuevo")
            p.add_argument("--check", action="store_true", help="solo tamaño y espacio libre")
            p.add_argument("--include-csv", action="store_true", help="extrae también csv_files/")
            p.add_argument("--keep-zip", action="store_true", help="no borra el zip al terminar")
            p.add_argument(
                "--from-zip", metavar="ZIP", help="extrae un zip ya descargado de la web"
            )
        p.set_defaults(func=fn)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
