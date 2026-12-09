"""Punto de entrada: ``credit-risk {download,schema,features,train,evaluate,drift}``."""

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
    """LazyFrames conformados al contrato; las tablas ausentes en el split se omiten."""
    from credit_risk.data.load import scan_table

    out = {}
    for t in tables:
        try:
            out[t] = scan_table(cfg.paths.raw, split, t, schema[t])
        except FileNotFoundError:
            print(f"[aviso] tabla {t} no encontrada en {split}, se omite")
    return out


def _schema(cfg, rebuild: bool = False):
    """Contrato de esquema: se lee de ``paths.schema_path`` o se infiere de train y se guarda.

    Incluye las columnas con flag de centinela, decididas en train y congeladas.
    """
    from credit_risk.data.leakage import sentinel_flag_columns
    from credit_risk.data.load import build_schema, load_schema, save_schema

    path = Path(cfg.paths.schema_path)
    if path.is_file() and not rebuild:
        return load_schema(path)
    schema = build_schema(cfg.paths.raw, _all_tables(cfg))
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
    schema = _schema(cfg)
    validate_policy(cfg.leakage, schema)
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
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "drift": cmd_drift,
    }.items():
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        if name == "train":
            p.add_argument("--model", default="configs/model_lgbm.yaml")
        if name in ("features", "train"):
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
