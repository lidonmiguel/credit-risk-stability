"""Punto de entrada: ``credit-risk {features,train,evaluate,drift}``."""

from __future__ import annotations

import argparse
from pathlib import Path


def cmd_features(args: argparse.Namespace) -> None:
    from credit_risk.config import load_config
    from credit_risk.data.aggregate import build_case_table
    from credit_risk.data.load import scan_base, scan_table

    cfg = load_config(args.config)
    out_dir = Path(cfg.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        base = scan_base(cfg.paths.raw, split)
        tables = {}
        for t in cfg.data.depth_tables:
            try:
                tables[t] = scan_table(cfg.paths.raw, split, t)
            except FileNotFoundError:
                print(f"[aviso] tabla {t} no encontrada en {split}, se omite")
        build_case_table(base, tables, cfg.data.id_col).sink_parquet(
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
        "features": cmd_features,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "drift": cmd_drift,
    }.items():
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        if name == "train":
            p.add_argument("--model", default="configs/model_lgbm.yaml")
        p.set_defaults(func=fn)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
