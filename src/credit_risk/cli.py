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
    from credit_risk.data.aggregate import build_case_table
    from credit_risk.data.leakage import apply_policies, validate_policy
    from credit_risk.data.load import load_sentinel_flags, scan_base
    from credit_risk.models.train import features_path

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    from credit_risk.data.records import split_schema

    schema = _schema(cfg)
    validate_policy(cfg.leakage, split_schema(schema, cfg.data.record_splits))
    flags = load_sentinel_flags(cfg.paths.schema_path)
    for split in ("train", "test"):
        base = scan_base(cfg.paths.raw, split, schema["base"])
        static = _scan_split(cfg, split, schema, cfg.data.static_tables)
        depth = _scan_split(cfg, split, schema, cfg.data.depth_tables)
        clean = apply_policies(
            {**static, **depth}, base, cfg.leakage, flags, cfg.data.id_col, cfg.data.date_col
        )
        out = features_path(cfg, split)
        out.parent.mkdir(parents=True, exist_ok=True)
        build_case_table(
            base,
            {t: clean[t] for t in depth},
            cfg.data.id_col,
            static_tables={t: clean[t] for t in static},
        ).sink_parquet(out)
        print(f"{split}: features ({cfg.leakage.mode}) guardadas en {out}")


def _static_dev_frame(cfg, schema):
    """Tablas estáticas de train en el modo de la config, solo semanas de desarrollo (R5)."""
    import polars as pl

    from credit_risk.data.aggregate import join_static_tables
    from credit_risk.data.leakage import apply_policies
    from credit_risk.data.load import load_sentinel_flags, scan_base

    d = cfg.data
    base = scan_base(cfg.paths.raw, "train", schema["base"])
    last_week = base.select(pl.col(d.week_col).max()).collect().item()
    last_dev = last_week - cfg.split.holdout_weeks
    static = _scan_split(cfg, "train", schema, d.static_tables)
    flags = load_sentinel_flags(cfg.paths.schema_path)
    clean = apply_policies(static, base, cfg.leakage, flags, d.id_col, d.date_col)
    lf = join_static_tables(base.select(d.id_col, d.week_col), clean, d.id_col)
    return lf.filter(pl.col(d.week_col) <= last_dev).collect(engine="streaming"), last_dev


def cmd_select_features(args: argparse.Namespace) -> None:
    import polars as pl

    from credit_risk.config import load_config
    from credit_risk.features.build import (
        MODEL_TYPES,
        feature_list_path,
        file_sha256,
        select_stable_features,
        write_feature_list,
    )

    cfg = load_config(args.config)
    if args.leakage_mode:
        cfg.leakage.mode = args.leakage_mode
    report = Path(cfg.features.stability_report)
    stability = pl.read_csv(report)
    dev, last_dev = _static_dev_frame(cfg, _schema(cfg))
    provenance = {"stability_report": report.as_posix(), "stability_sha256": file_sha256(report)}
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
    train(cfg, args.model)


def cmd_evaluate(args: argparse.Namespace) -> None:
    raise NotImplementedError("Semana 4: evaluación OOT completa + fairness + informe")


def cmd_drift(args: argparse.Namespace) -> None:
    raise NotImplementedError(
        "Semana 5: generar reports/drift_report.csv con monitoring.drift_report"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in {
        "download": cmd_download,
        "schema": cmd_schema,
        "features": cmd_features,
        "select-features": cmd_select_features,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "drift": cmd_drift,
    }.items():
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        if name == "train":
            p.add_argument("--model", default="configs/model_lgbm.yaml")
        if name == "select-features":
            p.add_argument(
                "--model-type",
                action="append",
                choices=["scorecard", "gbdt"],
                help="repetible; por defecto, todos",
            )
        if name in ("features", "select-features", "train"):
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
