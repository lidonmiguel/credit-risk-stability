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


def _schema(cfg, rebuild: bool = False):
    """Contrato de esquema: se lee de ``paths.schema_path`` o se infiere de train y se guarda."""
    from credit_risk.data.load import build_schema, load_schema, save_schema

    path = Path(cfg.paths.schema_path)
    if path.is_file() and not rebuild:
        return load_schema(path)
    schema = build_schema(cfg.paths.raw, _all_tables(cfg))
    save_schema(schema, path)
    n_cols = sum(len(c) for c in schema.values())
    print(f"Esquema inferido de train: {len(schema)} tablas, {n_cols} columnas → {path}")
    return schema


def cmd_schema(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config

    _schema(load_config(args.config), rebuild=True)


def cmd_features(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config
    from credit_risk.data.aggregate import build_case_table
    from credit_risk.data.load import scan_base, scan_table

    cfg = load_config(args.config)
    schema = _schema(cfg)
    out_dir = Path(cfg.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        base = scan_base(cfg.paths.raw, split, schema["base"])
        static = {t: scan_table(cfg.paths.raw, split, t, schema[t]) for t in cfg.data.static_tables}
        tables = {}
        for t in cfg.data.depth_tables:
            try:
                tables[t] = scan_table(cfg.paths.raw, split, t, schema[t])
            except FileNotFoundError:
                print(f"[aviso] tabla {t} no encontrada en {split}, se omite")
        build_case_table(base, tables, cfg.data.id_col, static_tables=static).sink_parquet(
            out_dir / f"{split}_features.parquet"
        )
        print(f"{split}: features guardadas en {out_dir}")


def cmd_train(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config
    from credit_risk.models.train import train

    train(load_config(args.config), args.model)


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
