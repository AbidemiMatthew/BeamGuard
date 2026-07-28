#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRIC_COLS = [
    "test_calibrated.top1",
    "test_calibrated.top3",
    "test_calibrated.top5",
    "test_calibrated.nll",
    "test_calibrated.ece",
    "planner_outage",
    "planner_gain_ratio",
    "planner_switch_rate",
]


def _summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    cols = [c for c in METRIC_COLS if c in df.columns]
    agg = df.groupby(group_cols)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}.{b}" for a, b in agg.columns]
    return agg.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create CSV and LaTeX tables from suite results.")
    parser.add_argument("--summary_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.summary_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "protocol_table": _summary(df, ["protocol"]),
        "modality_table": _summary(df, ["modalities"]),
    }
    if "risk_budget" in df.columns:
        tables["risk_budget_table"] = _summary(df, ["risk_budget"])

    for name, table in tables.items():
        csv_path = out_dir / f"{name}.csv"
        tex_path = out_dir / f"{name}.tex"
        table.to_csv(csv_path, index=False)
        tex_path.write_text(table.to_latex(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"Wrote {csv_path} and {tex_path}")


if __name__ == "__main__":
    main()
