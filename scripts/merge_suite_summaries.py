#!/usr/bin/env python3
"""Merge BeamGuard suite summary CSV files.

Usage example:
  python merge_suite_summaries_fixed.py \
    --inputs a.csv b.csv c.csv \
    --out_csv merged/suite_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_KEYS = [
    "protocol",
    "target_shot_frac",
    "seed",
    "modalities",
    "power_budget_L",
    "risk_budget",
]


def existing_paths(paths: Iterable[str]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.exists():
            found.append(p)
        else:
            print(f"[warn] missing input, skipping: {p}")
    return found


def merge_csvs(inputs: list[Path], dedupe_keys: list[str]) -> pd.DataFrame:
    if not inputs:
        raise FileNotFoundError("No existing input CSV files were found.")

    dfs: list[pd.DataFrame] = []
    for p in inputs:
        df = pd.read_csv(p)
        missing_cols = [c for c in dedupe_keys if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Input {p} is missing required columns: {missing_cols}")
        df["__source_csv"] = str(p)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.drop_duplicates(subset=dedupe_keys, keep="last")
    merged = merged.sort_values(dedupe_keys).reset_index(drop=True)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge BeamGuard suite summary CSV files and remove duplicate experiment rows."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input suite_summary.csv files to merge.",
    )
    parser.add_argument(
        "--out_csv",
        required=True,
        help="Output path for the merged CSV.",
    )
    parser.add_argument(
        "--dedupe_keys",
        nargs="+",
        default=DEFAULT_KEYS,
        help="Columns that define a unique experiment row.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = existing_paths(args.inputs)
    merged = merge_csvs(inputs, args.dedupe_keys)

    out_csv = Path(args.out_csv).expanduser()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    print(f"Merged {len(inputs)} input file(s) into {len(merged)} unique rows")
    print(f"Saved merged summary to: {out_csv}")


if __name__ == "__main__":
    main()
