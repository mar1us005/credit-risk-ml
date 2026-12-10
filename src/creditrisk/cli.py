"""creditrisk generate | train"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import generate
from .train import save, train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="creditrisk")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write the synthetic applications to CSV")
    g.add_argument("--out", type=Path, default=Path("artifacts/applications.csv"))
    g.add_argument("--rows", type=int, default=30_000)
    t = sub.add_parser("train", help="train, choose, calibrate, evaluate out of time, save model and report")
    t.add_argument("--data", type=Path, help="CSV from 'generate' (generated in memory if omitted)")
    t.add_argument("--out", type=Path, default=Path("artifacts"))
    t.add_argument("--no-torch", action="store_true", help="skip the PyTorch candidate")
    args = parser.parse_args(argv)

    if args.command == "generate":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        generate(args.rows).to_csv(args.out, index=False)
        print(f"{args.rows} applications -> {args.out}")
        return

    frame = pd.read_csv(args.data) if args.data else generate()
    result = train(frame, include_torch=False if args.no_torch else None)
    path = save(result, args.out)
    print(result.comparison.to_string(index=False))
    print(f"\nchosen: {result.chosen}; out-of-time test: {result.test}")
    print(f"model -> {path}, report -> {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
