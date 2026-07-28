#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from beamguard.data import make_protocol_splits
from beamguard.data.split_protocol import ProtocolConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare segment-level protocol splits for S32/S33.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--protocol", type=str, default="joint_day_night")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--target_shot_frac", type=float, default=None)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    splits = make_protocol_splits(manifest=manifest, protocol=args.protocol, target_shot_frac=args.target_shot_frac)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        path = out_dir / f"{args.protocol}_{name}.csv"
        split_df.to_csv(path, index=False)
        print(f"Wrote {name} split to {path} ({len(split_df)} rows)")


if __name__ == "__main__":
    main()
