#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Make the project root importable even when this file is run as
# `python scripts/audit_splits.py ...` from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from beamguard.data import make_protocol_splits  # noqa: E402


def _window_count_for_segment(n_frames: int, history: int, horizon: int, stride: int) -> int:
    length = history + horizon
    if n_frames < length:
        return 0
    return 1 + (n_frames - length) // stride


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit split integrity and leakage for a protocol.")
    ap.add_argument("--manifest", required=True, type=str)
    ap.add_argument("--protocol", required=True, type=str)
    ap.add_argument("--target_shot_frac", default=None, type=float)
    ap.add_argument("--history", default=8, type=int)
    ap.add_argument("--horizon", default=5, type=int)
    ap.add_argument("--stride", default=1, type=int)
    ap.add_argument("--out_json", default=None, type=str)
    args = ap.parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    df = pd.read_csv(manifest_path)
    splits = make_protocol_splits(
        manifest=df,
        protocol=str(args.protocol),
        target_shot_frac=args.target_shot_frac,
    )

    summary: dict = {
        "manifest": str(manifest_path),
        "protocol": str(args.protocol),
        "target_shot_frac": args.target_shot_frac,
        "history": int(args.history),
        "horizon": int(args.horizon),
        "stride": int(args.stride),
        "split_rows": {},
        "split_segments": {},
        "split_windows_estimated": {},
        "segment_overlap": {},
        "frame_overlap": {},
        "scenario_mix": {},
    }

    seg_sets = {}
    frame_sets = {}
    failures = []

    for name, split_df in splits.items():
        split_df = split_df.sort_values(["scenario", "segment_id", "frame_idx"]).reset_index(drop=True)
        summary["split_rows"][name] = int(len(split_df))
        summary["split_segments"][name] = int(split_df[["scenario", "segment_id"]].drop_duplicates().shape[0])
        summary["scenario_mix"][name] = {
            str(k): int(v) for k, v in split_df.groupby("scenario").size().to_dict().items()
        }
        seg_sets[name] = set(map(tuple, split_df[["scenario", "segment_id"]].drop_duplicates().to_numpy().tolist()))
        frame_sets[name] = set(map(tuple, split_df[["scenario", "segment_id", "frame_idx"]].to_numpy().tolist()))

        wc = 0
        for (_, _), g in split_df.groupby(["scenario", "segment_id"], sort=False):
            n = len(g)
            wc += _window_count_for_segment(n, args.history, args.horizon, args.stride)
        summary["split_windows_estimated"][name] = int(wc)

        # Internal continuity per split/segment
        for (sc, seg), g in split_df.groupby(["scenario", "segment_id"], sort=False):
            g = g.sort_values("frame_idx")
            fidx = g["frame_idx"].to_numpy()
            if len(fidx) > 1 and not ((fidx[1:] - fidx[:-1]) == 1).all():
                failures.append(f"non-contiguous frame_idx inside split={name} scenario={sc} segment={seg}")

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            seg_overlap = sorted(seg_sets[a].intersection(seg_sets[b]))
            frame_overlap = sorted(frame_sets[a].intersection(frame_sets[b]))
            summary["segment_overlap"][f"{a}__{b}"] = len(seg_overlap)
            summary["frame_overlap"][f"{a}__{b}"] = len(frame_overlap)
            if seg_overlap:
                failures.append(f"segment overlap {a}/{b}: {len(seg_overlap)}")
            if frame_overlap:
                failures.append(f"frame overlap {a}/{b}: {len(frame_overlap)}")

    out_json = Path(args.out_json) if args.out_json else manifest_path.with_name(f"{manifest_path.stem}.{args.protocol}.audit_splits.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if failures:
        raise SystemExit("AUDIT FAILED: " + "; ".join(failures))


if __name__ == "__main__":
    main()
