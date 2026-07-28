#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "scenario",
    "segment_id",
    "frame_idx",
    "raw_frame_id",
    "timestamp_ms",
    "best_beam",
    "image_path",
    "radar_path",
    "lidar_path",
    "gps_path",
    "power_path",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit standardized manifest integrity.")
    ap.add_argument("--manifest", required=True, type=str)
    ap.add_argument("--root", required=True, type=str, help="Root standardized directory that manifest paths are relative to.")
    ap.add_argument("--num_beams", default=64, type=int)
    ap.add_argument("--out_json", default=None, type=str)
    ap.add_argument("--out_missing_csv", default=None, type=str)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    root = Path(args.root)
    df = pd.read_csv(manifest_path)

    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise SystemExit(f"Manifest missing required columns: {missing_cols}")

    summary: dict = {
        "manifest": str(manifest_path),
        "root": str(root),
        "rows": int(len(df)),
        "scenarios": sorted(df["scenario"].drop_duplicates().tolist()),
        "segment_count": int(df[["scenario", "segment_id"]].drop_duplicates().shape[0]),
        "rows_per_scenario": {str(k): int(v) for k, v in df.groupby("scenario").size().to_dict().items()},
        "segments_per_scenario": {
            str(k): int(v) for k, v in df.groupby("scenario")["segment_id"].nunique().to_dict().items()
        },
    }

    dup_frame = df.duplicated(subset=["scenario", "segment_id", "frame_idx"]).sum()
    dup_raw = df.duplicated(subset=["scenario", "segment_id", "raw_frame_id"]).sum()
    summary["duplicate_segment_frame_rows"] = int(dup_frame)
    summary["duplicate_segment_raw_rows"] = int(dup_raw)

    beam_min = int(df["best_beam"].min())
    beam_max = int(df["best_beam"].max())
    out_of_range = int(((df["best_beam"] < 0) | (df["best_beam"] >= int(args.num_beams))).sum())
    summary["best_beam_range"] = {"min": beam_min, "max": beam_max, "out_of_range_count": out_of_range}

    # Segment continuity checks.
    continuity = []
    bad_segments = []
    for (scenario, seg), g in df.groupby(["scenario", "segment_id"], sort=False):
        g = g.sort_values("frame_idx")
        frame_idx = g["frame_idx"].to_numpy()
        raw_idx = g["raw_frame_id"].to_numpy()
        ts = g["timestamp_ms"].to_numpy()
        contiguous_frame_idx = bool((frame_idx == range(frame_idx[0], frame_idx[0] + len(frame_idx))).all())
        monotonic_raw = bool((raw_idx[1:] > raw_idx[:-1]).all()) if len(raw_idx) > 1 else True
        monotonic_ts = bool((ts[1:] > ts[:-1]).all()) if len(ts) > 1 else True
        continuity.append({
            "scenario": int(scenario),
            "segment_id": str(seg),
            "length": int(len(g)),
            "frame_idx_start": int(frame_idx[0]),
            "frame_idx_end": int(frame_idx[-1]),
            "contiguous_frame_idx": contiguous_frame_idx,
            "monotonic_raw_frame_id": monotonic_raw,
            "monotonic_timestamp_ms": monotonic_ts,
        })
        if not (contiguous_frame_idx and monotonic_raw and monotonic_ts):
            bad_segments.append({"scenario": int(scenario), "segment_id": str(seg)})

    summary["bad_continuity_segments"] = bad_segments[:50]
    summary["bad_continuity_segment_count"] = int(len(bad_segments))

    missing = []
    cols = ["image_path", "radar_path", "lidar_path", "gps_path", "power_path"]
    for idx, row in df.iterrows():
        for c in cols:
            p = root / str(row[c])
            if not p.exists():
                missing.append({"row_idx": int(idx), "column": c, "path": str(p)})

    summary["missing_files_total"] = int(len(missing))
    summary["missing_files_by_column"] = dict(Counter(m["column"] for m in missing))
    summary["missing_files_first10"] = missing[:10]

    out_json = Path(args.out_json) if args.out_json else manifest_path.with_suffix(".audit_manifest.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if missing:
        out_missing_csv = Path(args.out_missing_csv) if args.out_missing_csv else manifest_path.with_name(manifest_path.stem + ".missing_files.csv")
        pd.DataFrame(missing).to_csv(out_missing_csv, index=False)
        print(f"Wrote missing file report to {out_missing_csv}")

    failures = []
    if dup_frame:
        failures.append(f"duplicate segment/frame rows: {dup_frame}")
    if dup_raw:
        failures.append(f"duplicate segment/raw rows: {dup_raw}")
    if out_of_range:
        failures.append(f"best_beam out-of-range count: {out_of_range}")
    if bad_segments:
        failures.append(f"bad continuity segments: {len(bad_segments)}")
    if missing:
        failures.append(f"missing files: {len(missing)}")
    if failures:
        raise SystemExit("AUDIT FAILED: " + "; ".join(failures))


if __name__ == "__main__":
    main()
